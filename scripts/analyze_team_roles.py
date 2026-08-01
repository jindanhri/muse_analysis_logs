#!/usr/bin/env python3
"""Analyze within-team action specialization and cross-task role persistence.

The analysis uses the strict Grid-4/Grid-5 PLAYER action extraction. It first
separates six mutually exclusive process stages, then repeats the stability
analysis with three coarser role families. All comparisons are normalized
within each four-player team-task so a generally busy player is not
automatically called a specialist.

Usage:
    python3 scripts/analyze_team_roles.py
    python3 scripts/analyze_team_roles.py --overwrite
    python3 scripts/analyze_team_roles.py --permutations 20000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "team_role_analysis_matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

try:
    from scripts import extract_player_actions as extraction
except ModuleNotFoundError:
    import extract_player_actions as extraction


DEFAULT_INPUT_PATH = extraction.DEFAULT_OUTPUT_DIR / extraction.EVENTS_FILENAME
DEFAULT_OUTPUT_DIR = Path("outputs/team_role_analysis")
DEFAULT_SEED = 20260727
DEFAULT_PERMUTATIONS = 20000
DEFAULT_BOOTSTRAPS = 10000

GRID_IDS = ("4", "5")
ACTIONS = extraction.TARGET_ACTIONS
PRODUCTIVE_ACTIONS = tuple(
    action for action in ACTIONS if action != "cooking_cancel"
)

ATOMIC_ROLES = (
    "supply",
    "handoff",
    "onion_prep",
    "soup_cook",
    "steak_cook",
    "delivery",
)
ROLE_FAMILIES = (
    "soup_production",
    "steak_production",
    "service_logistics",
)
ROLE_LABELS = {
    "supply": "Supply",
    "handoff": "Tabletop handoff",
    "onion_prep": "Onion prep",
    "soup_cook": "Soup cooking",
    "steak_cook": "Steak cooking",
    "delivery": "Delivery",
    "soup_production": "Soup production",
    "steak_production": "Steak production",
    "service_logistics": "Service / logistics",
}
ROLE_SHORT_LABELS = {
    **ROLE_LABELS,
    "handoff": "Handoff",
    "service_logistics": "Service",
}
ROLE_COLORS = {
    "supply": "#4c78a8",
    "handoff": "#72b7b2",
    "onion_prep": "#54a24b",
    "soup_cook": "#8ab17d",
    "steak_cook": "#e45756",
    "delivery": "#b279a2",
    "soup_production": "#54a24b",
    "steak_production": "#e45756",
    "service_logistics": "#4c78a8",
}
ACTION_LABELS = {
    "pickup": "Logged pickup",
    "drop": "Drop",
    "cooking_start": "Cooking start",
    "cooking_cancel": "Cooking cancel",
    "deliver": "Deliver",
}
ACTION_COLORS = {
    "pickup": "#4c78a8",
    "drop": "#f58518",
    "cooking_start": "#54a24b",
    "cooking_cancel": "#b279a2",
    "deliver": "#e45756",
}
STATION_ROLES = {
    "chopping_board": "onion_prep",
    "stove": "soup_cook",
    "frying_pan": "steak_cook",
}
FAMILY_BY_ATOMIC_ROLE = {
    "supply": "service_logistics",
    "handoff": "service_logistics",
    "onion_prep": "soup_production",
    "soup_cook": "soup_production",
    "steak_cook": "steak_production",
    "delivery": "service_logistics",
}

PRIMARY_MINIMUM_COUNT = 5
PRIMARY_RCA_THRESHOLD = 1.25
PRIMARY_RESIDUAL_THRESHOLD = 1.96
SENSITIVITY_RCA_THRESHOLDS = (1.15, 1.25, 1.50)

PLAYER_ROLE_FILENAME = "player_task_role_profiles.csv"
PLAYER_FAMILY_FILENAME = "player_task_role_family_profiles.csv"
PLAYER_ACTION_FILENAME = "player_task_action_shares.csv"
PLAYER_PERSISTENCE_FILENAME = "player_role_persistence.csv"
ACTION_SUMMARY_FILENAME = "within_team_action_distribution.csv"
ROLE_STABILITY_FILENAME = "role_specific_stability.csv"
STABILITY_SUMMARY_FILENAME = "role_persistence_summary.csv"
TRANSITION_FILENAME = "dominant_role_transitions.csv"
BREADTH_FILENAME = "role_breadth_distribution.csv"
TEAM_DIVISION_FILENAME = "team_task_division_of_labor.csv"
TEAM_DIVISION_SUMMARY_FILENAME = "team_division_of_labor_summary.csv"
ROLE_ITEM_FILENAME = "atomic_role_item_counts.csv"
CLASSIFICATION_AUDIT_FILENAME = "role_classification_audit.csv"
REPORT_FILENAME = "REPORT.md"
FIGURES_DIRNAME = "figures"

ACTION_SHARE_FIGURE = "fig_01_within_team_action_shares"
ROLE_SCATTER_FIGURE = "fig_02_atomic_role_persistence"
TRANSITION_FIGURE = "fig_03_dominant_role_transitions"
BREADTH_FIGURE = "fig_04_role_breadth"
DIVISION_FIGURE = "fig_05_team_division_of_labor"
NULL_FIGURE = "fig_06_persistence_vs_null"


@dataclass(frozen=True, order=True)
class PlayerIdentity:
    """Stable participant identity within a retained room."""

    cohort: str
    study_id: str
    room_id: str
    participant_id: str
    player_slot: int

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.cohort, self.room_id, self.participant_id)

    @property
    def room_key(self) -> tuple[str, str]:
        return (self.cohort, self.room_id)


@dataclass
class TeamRoleData:
    """Validated counts needed for the role analysis."""

    players: tuple[PlayerIdentity, ...]
    task_windows: dict[
        tuple[str, str, str], extraction.TaskWindow
    ]
    grid_names: dict[str, str]
    action_counts: Counter[tuple[PlayerIdentity, str, str]]
    atomic_counts: Counter[tuple[PlayerIdentity, str, str]]
    family_counts: Counter[tuple[PlayerIdentity, str, str]]
    role_item_events: Counter[tuple[str, str, str]]
    role_item_units: Counter[tuple[str, str, str]]
    classification_counts: Counter[
        tuple[str, str, str, str]
    ]
    strict_event_count: int
    productive_event_count: int
    cancellation_count: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze within-team role specialization and persistence across "
            "the two strict main tasks."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Extracted PLAYER action CSV (default: {DEFAULT_INPUT_PATH}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=DEFAULT_PERMUTATIONS,
        help=(
            "Within-room Monte Carlo permutations for stability nulls "
            f"(default: {DEFAULT_PERMUTATIONS})."
        ),
    )
    parser.add_argument(
        "--bootstraps",
        type=int,
        default=DEFAULT_BOOTSTRAPS,
        help=(
            "Room-cluster bootstrap replicates "
            f"(default: {DEFAULT_BOOTSTRAPS})."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing analysis output directory.",
    )
    args = parser.parse_args(argv)
    if args.permutations < 100:
        parser.error("--permutations must be at least 100")
    if args.bootstraps < 100:
        parser.error("--bootstraps must be at least 100")
    return args


def clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def require_fields(
    fields: Sequence[str],
    required: Sequence[str],
    path: Path,
) -> None:
    missing = sorted(set(required) - set(fields))
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {', '.join(missing)}"
        )


def parse_int(value: Any, label: str) -> int:
    try:
        return int(clean(value))
    except ValueError as error:
        raise ValueError(
            f"{label} must be an integer; found {value!r}"
        ) from error


def parse_json_object(value: Any, label: str) -> dict[str, Any]:
    text = clean(value)
    if not text:
        raise ValueError(f"{label} is blank")
    try:
        result = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is invalid JSON") from error
    if not isinstance(result, dict):
        raise ValueError(f"{label} must be a JSON object")
    return result


def parse_json_list(value: Any, label: str) -> list[Any]:
    text = clean(value)
    if not text:
        return []
    try:
        result = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is invalid JSON") from error
    if not isinstance(result, list):
        raise ValueError(f"{label} must be a JSON list")
    return result


def station_role(
    value: Any,
    label: str,
) -> str:
    station = parse_json_object(value, label)
    name = clean(station.get("name"))
    try:
        return STATION_ROLES[name]
    except KeyError as error:
        raise ValueError(
            f"{label} has unknown station name {name!r}"
        ) from error


def classify_atomic_role(
    row: Mapping[str, Any],
    label: str = "event",
) -> str | None:
    """Map one normalized event to a productive process role.

    ``cooking_cancel`` is validated but returns ``None`` because it is treated
    as rework/diagnostic behavior rather than a productive role.
    """

    action = clean(row.get("action"))
    if action == "deliver":
        return "delivery"
    if action == "cooking_cancel":
        station_role(row.get("stationJson"), f"{label} stationJson")
        return None
    if action == "cooking_start":
        return station_role(
            row.get("stationJson"),
            f"{label} stationJson",
        )
    if action == "drop":
        destination = parse_json_object(
            row.get("destinationJson"),
            f"{label} destinationJson",
        )
        if clean(destination.get("type")) != "station":
            raise ValueError(f"{label} drop destination is not a station")
        name = clean(destination.get("name"))
        if name not in STATION_ROLES:
            raise ValueError(
                f"{label} drop has unknown station name {name!r}"
            )
        return STATION_ROLES[name]
    if action != "pickup":
        raise ValueError(f"{label} has unexpected action {action!r}")

    destination_text = clean(row.get("destinationJson"))
    source_text = clean(row.get("sourceJson"))
    if destination_text:
        if source_text:
            raise ValueError(
                f"{label} pickup has both source and destination"
            )
        destination = parse_json_object(
            destination_text,
            f"{label} destinationJson",
        )
        if clean(destination.get("type")) != "tabletop":
            raise ValueError(
                f"{label} pickup set-down destination is not tabletop"
            )
        return "handoff"
    if not source_text:
        raise ValueError(f"{label} pickup lacks source and destination")

    source = parse_json_object(source_text, f"{label} sourceJson")
    source_type = clean(source.get("type"))
    if source_type == "spawner":
        return "supply"
    if source_type == "tabletop":
        return "handoff"
    if source_type != "station":
        raise ValueError(
            f"{label} pickup has unknown source type {source_type!r}"
        )
    name = clean(source.get("name"))
    if name not in STATION_ROLES:
        raise ValueError(
            f"{label} pickup has unknown station name {name!r}"
        )
    return STATION_ROLES[name]


def classify_payload_variant(
    row: Mapping[str, Any],
    atomic_role: str | None,
) -> str:
    action = clean(row.get("action"))
    if action == "pickup":
        if clean(row.get("destinationJson")):
            return "tabletop_set_down_logged_as_pickup"
        source = parse_json_object(row.get("sourceJson"), "sourceJson")
        source_type = clean(source.get("type"))
        source_name = clean(source.get("name"))
        return (
            f"pickup_from_{source_type}"
            + (f"_{source_name}" if source_name else "")
        )
    if action == "drop":
        return f"drop_into_{atomic_role}"
    if action in {"cooking_start", "cooking_cancel"}:
        return action
    return "deliver"


def load_players_and_windows(
    specs: Sequence[extraction.CohortSpec],
) -> tuple[
    tuple[PlayerIdentity, ...],
    dict[tuple[str, str, str], extraction.TaskWindow],
]:
    players: list[PlayerIdentity] = []
    windows: dict[
        tuple[str, str, str], extraction.TaskWindow
    ] = {}
    for spec in specs:
        context = extraction.load_cohort_context(spec)
        for participant in context.roster_participants:
            players.append(
                PlayerIdentity(
                    cohort=participant.cohort,
                    study_id=participant.study_id,
                    room_id=participant.room_id,
                    participant_id=participant.participant_id,
                    player_slot=participant.player_slot,
                )
            )
        for (room_id, grid_id), window in context.task_windows.items():
            if grid_id in GRID_IDS:
                windows[(spec.cohort, room_id, grid_id)] = window

    if len(players) != len(set(player.key for player in players)):
        raise ValueError("Canonical roster repeats a player analysis key")
    room_sizes = Counter(player.room_key for player in players)
    invalid_sizes = {
        key: size for key, size in room_sizes.items() if size != 4
    }
    if invalid_sizes:
        raise ValueError(
            f"Canonical analysis requires four-player teams: {invalid_sizes}"
        )
    for room_key in room_sizes:
        if any(room_key + (grid_id,) not in windows for grid_id in GRID_IDS):
            raise ValueError(
                f"Room {room_key} lacks a Grid-4/Grid-5 task window"
            )
    return tuple(sorted(players)), windows


def item_name_counter(
    row: Mapping[str, Any],
    label: str,
) -> Counter[str]:
    items = parse_json_list(row.get("itemsJson"), f"{label} itemsJson")
    result: Counter[str] = Counter()
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"{label} itemsJson[{index}] is not an object")
        name = clean(item.get("name"))
        if not name:
            raise ValueError(f"{label} itemsJson[{index}] lacks a name")
        result[name] += 1
    return result


def load_role_data(
    input_path: Path,
    players: tuple[PlayerIdentity, ...],
    windows: dict[
        tuple[str, str, str], extraction.TaskWindow
    ],
) -> TeamRoleData:
    if not input_path.is_file():
        raise FileNotFoundError(f"Action extraction does not exist: {input_path}")

    roster = {player.key: player for player in players}
    action_counts: Counter[
        tuple[PlayerIdentity, str, str]
    ] = Counter()
    atomic_counts: Counter[
        tuple[PlayerIdentity, str, str]
    ] = Counter()
    family_counts: Counter[
        tuple[PlayerIdentity, str, str]
    ] = Counter()
    role_item_events: Counter[tuple[str, str, str]] = Counter()
    role_item_units: Counter[tuple[str, str, str]] = Counter()
    classification_counts: Counter[
        tuple[str, str, str, str]
    ] = Counter()
    grid_names: dict[str, str] = {}
    strict_event_count = 0
    productive_event_count = 0
    cancellation_count = 0

    required = [
        "cohort",
        "studyId",
        "roomId",
        "SK",
        "time",
        "action",
        "participantId",
        "playerSlot",
        "gridId",
        "gridName",
        "isPrimaryTaskGrid",
        "inPrimaryTaskWindow",
        "itemsJson",
        "sourceJson",
        "destinationJson",
        "stationJson",
    ]
    seen_events: set[tuple[str, str]] = set()
    with input_path.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        require_fields(list(reader.fieldnames or []), required, input_path)
        for row_number, row in enumerate(reader, start=2):
            if (
                clean(row["isPrimaryTaskGrid"]) != "true"
                or clean(row["inPrimaryTaskWindow"]) != "true"
            ):
                continue
            label = f"{input_path} row {row_number}"
            action = clean(row["action"])
            if action not in ACTIONS:
                raise ValueError(f"{label} has unexpected action {action!r}")
            grid_id = clean(row["gridId"])
            if grid_id not in GRID_IDS:
                raise ValueError(f"{label} has unexpected grid {grid_id!r}")
            player_key = (
                clean(row["cohort"]),
                clean(row["roomId"]),
                clean(row["participantId"]),
            )
            player = roster.get(player_key)
            if player is None:
                raise ValueError(f"{label} is outside the canonical roster")
            if clean(row["studyId"]) != player.study_id:
                raise ValueError(f"{label} study/roster mismatch")
            if parse_int(row["playerSlot"], f"{label} playerSlot") != (
                player.player_slot
            ):
                raise ValueError(f"{label} player-slot mismatch")
            window_key = (
                player.cohort,
                player.room_id,
                grid_id,
            )
            window = windows.get(window_key)
            if window is None:
                raise ValueError(f"{label} lacks a task window")
            timestamp = parse_int(row["time"], f"{label} time")
            if not window.contains(timestamp):
                raise ValueError(
                    f"{label} is marked strict-window but falls outside it"
                )
            event_key = (player.cohort, clean(row["SK"]))
            if event_key in seen_events:
                raise ValueError(f"{label} duplicates cohort/SK {event_key}")
            seen_events.add(event_key)

            grid_name = clean(row["gridName"])
            prior_name = grid_names.get(grid_id)
            if prior_name is not None and prior_name != grid_name:
                raise ValueError(
                    f"Grid {grid_id} has inconsistent names "
                    f"{prior_name!r}/{grid_name!r}"
                )
            grid_names[grid_id] = grid_name

            atomic_role = classify_atomic_role(row, label)
            payload_variant = classify_payload_variant(row, atomic_role)
            family = (
                FAMILY_BY_ATOMIC_ROLE[atomic_role]
                if atomic_role is not None
                else ""
            )
            classification_counts[
                (
                    action,
                    payload_variant,
                    atomic_role or "excluded_rework",
                    family or "excluded_rework",
                )
            ] += 1
            strict_event_count += 1
            action_counts[(player, grid_id, action)] += 1
            if atomic_role is None:
                cancellation_count += 1
                continue

            productive_event_count += 1
            atomic_counts[(player, grid_id, atomic_role)] += 1
            family_counts[(player, grid_id, family)] += 1
            items = item_name_counter(row, label)
            for item_name, units in items.items():
                role_item_events[(atomic_role, item_name, action)] += 1
                role_item_units[(atomic_role, item_name, action)] += units

    if set(grid_names) != set(GRID_IDS):
        raise ValueError("Action extraction lacks one of the two main grids")
    return TeamRoleData(
        players=players,
        task_windows=windows,
        grid_names=grid_names,
        action_counts=action_counts,
        atomic_counts=atomic_counts,
        family_counts=family_counts,
        role_item_events=role_item_events,
        role_item_units=role_item_units,
        classification_counts=classification_counts,
        strict_event_count=strict_event_count,
        productive_event_count=productive_event_count,
        cancellation_count=cancellation_count,
    )


def calculate_specialization_metrics(
    observed: int | float,
    player_total: int | float,
    team_role_total: int | float,
    team_total: int | float,
) -> dict[str, float]:
    """Return workload-adjusted specialization metrics for one table cell."""

    values = (observed, player_total, team_role_total, team_total)
    if any(value < 0 for value in values):
        raise ValueError("Specialization inputs must be non-negative")
    if team_total <= 0:
        raise ValueError("team_total must be positive")
    if player_total > team_total or team_role_total > team_total:
        raise ValueError("Marginal totals cannot exceed team_total")
    expected = player_total * team_role_total / team_total
    rca = observed / expected if expected > 0 else 0.0
    log_enrichment = math.log2(
        (observed + 0.5) / (expected + 0.5)
    )
    denominator_term = (
        expected
        * (1.0 - player_total / team_total)
        * (1.0 - team_role_total / team_total)
    )
    adjusted_residual = (
        (observed - expected) / math.sqrt(denominator_term)
        if denominator_term > 0
        else 0.0
    )
    return {
        "expected": expected,
        "rca": rca,
        "log2Enrichment": log_enrichment,
        "adjustedResidual": adjusted_residual,
    }


def dominant_role(
    metrics_by_role: Mapping[str, Mapping[str, float]],
    role_order: Sequence[str],
) -> str:
    if not role_order:
        raise ValueError("role_order cannot be empty")
    missing = [role for role in role_order if role not in metrics_by_role]
    if missing:
        raise ValueError(f"Role metrics are missing: {', '.join(missing)}")
    return max(
        role_order,
        key=lambda role: float(
            metrics_by_role[role]["adjustedResidual"]
        ),
    )


def count_active_roles(
    observed_by_role: Mapping[str, int | float],
    role_order: Sequence[str],
) -> tuple[str, ...]:
    return tuple(
        role
        for role in role_order
        if float(observed_by_role.get(role, 0)) > 0
    )


def count_specialized_roles(
    metrics_by_role: Mapping[str, Mapping[str, float]],
    minimum_count: int = PRIMARY_MINIMUM_COUNT,
    rca_threshold: float = PRIMARY_RCA_THRESHOLD,
    residual_threshold: float = PRIMARY_RESIDUAL_THRESHOLD,
) -> tuple[str, ...]:
    if minimum_count < 0:
        raise ValueError("minimum_count cannot be negative")
    return tuple(
        role
        for role, metrics in metrics_by_role.items()
        if float(metrics["observed"]) >= minimum_count
        and float(metrics["rca"]) >= rca_threshold
        and float(metrics["adjustedResidual"]) >= residual_threshold
    )


def cosine_similarity(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    if len(left) != len(right):
        raise ValueError("Cosine vectors must have the same length")
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denominator) if denominator else 0.0


def grid_position(
    data: TeamRoleData,
    player: PlayerIdentity,
    grid_id: str,
) -> int:
    windows = {
        candidate: data.task_windows[
            (player.cohort, player.room_id, candidate)
        ]
        for candidate in GRID_IDS
    }
    ordered = sorted(GRID_IDS, key=lambda candidate: windows[candidate].start_ms)
    return ordered.index(grid_id) + 1


def profile_field(role: str, suffix: str) -> str:
    return f"{role}_{suffix}"


def role_profile_fields(roles: Sequence[str]) -> list[str]:
    fields = [
        "cohort",
        "studyId",
        "roomId",
        "participantId",
        "playerSlot",
        "gridId",
        "gridName",
        "chronologicalTaskPosition",
        "productiveActionCount",
        "teamProductiveActionCount",
        "workloadShare",
    ]
    for role in roles:
        fields.extend(
            [
                profile_field(role, "count"),
                profile_field(role, "playerMixShare"),
                profile_field(role, "teamContributionShare"),
                profile_field(role, "teamBaseRate"),
                profile_field(role, "expected"),
                profile_field(role, "rca"),
                profile_field(role, "log2Enrichment"),
                profile_field(role, "adjustedResidual"),
                profile_field(role, "isStrongSpecialization"),
            ]
        )
    fields.extend(
        [
            "activeRoleCount",
            "activeRolesJson",
            "specializedRoleCount",
            "specializedRolesJson",
            "dominantRole",
            "dominantRoleLabel",
        ]
    )
    return fields


def build_player_task_role_rows(
    data: TeamRoleData,
    taxonomy: str = "atomic",
) -> list[dict[str, Any]]:
    if taxonomy == "atomic":
        roles = ATOMIC_ROLES
        counts = data.atomic_counts
    elif taxonomy == "family":
        roles = ROLE_FAMILIES
        counts = data.family_counts
    else:
        raise ValueError(f"Unknown taxonomy {taxonomy!r}")

    team_role_totals: Counter[tuple[str, str, str, str]] = Counter()
    player_totals: Counter[tuple[PlayerIdentity, str]] = Counter()
    team_totals: Counter[tuple[str, str, str]] = Counter()
    for (player, grid_id, role), count in counts.items():
        team_key = (player.cohort, player.room_id, grid_id)
        team_role_totals[team_key + (role,)] += count
        player_totals[(player, grid_id)] += count
        team_totals[team_key] += count

    rows: list[dict[str, Any]] = []
    for player in data.players:
        for grid_id in GRID_IDS:
            team_key = (player.cohort, player.room_id, grid_id)
            player_total = player_totals[(player, grid_id)]
            team_total = team_totals[team_key]
            if team_total <= 0:
                raise ValueError(f"Team-task {team_key} has no role events")
            observed_by_role = {
                role: counts[(player, grid_id, role)]
                for role in roles
            }
            metrics_by_role: dict[str, dict[str, float]] = {}
            row: dict[str, Any] = {
                "cohort": player.cohort,
                "studyId": player.study_id,
                "roomId": player.room_id,
                "participantId": player.participant_id,
                "playerSlot": player.player_slot,
                "gridId": grid_id,
                "gridName": data.grid_names[grid_id],
                "chronologicalTaskPosition": grid_position(
                    data, player, grid_id
                ),
                "productiveActionCount": player_total,
                "teamProductiveActionCount": team_total,
                "workloadShare": player_total / team_total,
            }
            for role in roles:
                observed = observed_by_role[role]
                team_role_total = team_role_totals[team_key + (role,)]
                metrics = calculate_specialization_metrics(
                    observed,
                    player_total,
                    team_role_total,
                    team_total,
                )
                metrics["observed"] = float(observed)
                metrics_by_role[role] = metrics
                row[profile_field(role, "count")] = observed
                row[profile_field(role, "playerMixShare")] = (
                    observed / player_total if player_total else 0.0
                )
                row[profile_field(role, "teamContributionShare")] = (
                    observed / team_role_total
                    if team_role_total
                    else 0.0
                )
                row[profile_field(role, "teamBaseRate")] = (
                    team_role_total / team_total
                )
                for metric in (
                    "expected",
                    "rca",
                    "log2Enrichment",
                    "adjustedResidual",
                ):
                    row[profile_field(role, metric)] = metrics[metric]

            active_roles = count_active_roles(observed_by_role, roles)
            specialized_roles = count_specialized_roles(metrics_by_role)
            for role in roles:
                row[profile_field(role, "isStrongSpecialization")] = (
                    role in specialized_roles
                )
            primary = dominant_role(metrics_by_role, roles)
            row["activeRoleCount"] = len(active_roles)
            row["activeRolesJson"] = json.dumps(
                active_roles, separators=(",", ":")
            )
            row["specializedRoleCount"] = len(specialized_roles)
            row["specializedRolesJson"] = json.dumps(
                specialized_roles, separators=(",", ":")
            )
            row["dominantRole"] = primary
            row["dominantRoleLabel"] = ROLE_LABELS[primary]
            rows.append(row)
    return rows


def build_player_action_rows(
    data: TeamRoleData,
) -> list[dict[str, Any]]:
    team_action_totals: Counter[tuple[str, str, str, str]] = Counter()
    player_totals: Counter[tuple[PlayerIdentity, str]] = Counter()
    team_totals: Counter[tuple[str, str, str]] = Counter()
    for (player, grid_id, action), count in data.action_counts.items():
        team_key = (player.cohort, player.room_id, grid_id)
        team_action_totals[team_key + (action,)] += count
        player_totals[(player, grid_id)] += count
        team_totals[team_key] += count

    rows: list[dict[str, Any]] = []
    for player in data.players:
        for grid_id in GRID_IDS:
            team_key = (player.cohort, player.room_id, grid_id)
            player_total = player_totals[(player, grid_id)]
            team_total = team_totals[team_key]
            for action in ACTIONS:
                observed = data.action_counts[(player, grid_id, action)]
                action_total = team_action_totals[team_key + (action,)]
                metrics = calculate_specialization_metrics(
                    observed,
                    player_total,
                    action_total,
                    team_total,
                )
                workload_share = player_total / team_total
                contribution_share = (
                    observed / action_total if action_total else 0.0
                )
                rows.append(
                    {
                        "cohort": player.cohort,
                        "studyId": player.study_id,
                        "roomId": player.room_id,
                        "participantId": player.participant_id,
                        "playerSlot": player.player_slot,
                        "gridId": grid_id,
                        "gridName": data.grid_names[grid_id],
                        "chronologicalTaskPosition": grid_position(
                            data, player, grid_id
                        ),
                        "action": action,
                        "actionLabel": ACTION_LABELS[action],
                        "playerActionCount": observed,
                        "teamActionCount": action_total,
                        "playerTotalActions": player_total,
                        "teamTotalActions": team_total,
                        "withinTeamActionShare": contribution_share,
                        "workloadShare": workload_share,
                        "excessShareOverWorkload": (
                            contribution_share - workload_share
                        ),
                        "expected": metrics["expected"],
                        "rca": metrics["rca"],
                        "adjustedResidual": metrics[
                            "adjustedResidual"
                        ],
                    }
                )
    return rows


def sample_sd(values: Sequence[float]) -> float:
    return float(np.std(np.asarray(values, dtype=float), ddof=1))


def quantile(values: Sequence[float], probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), probability))


def safe_spearman(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    if len(left) < 2:
        return float("nan")
    if len(set(left)) < 2 or len(set(right)) < 2:
        return float("nan")
    return float(spearmanr(left, right).correlation)


def safe_pearson(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    if len(left) < 2:
        return float("nan")
    if np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(pearsonr(left, right)[0])


def effective_contributors(shares: Sequence[float]) -> float:
    denominator = sum(float(value) ** 2 for value in shares)
    return 1.0 / denominator if denominator else 0.0


def unique_maximum_label(
    values: Mapping[str, float],
    tolerance: float = 1e-12,
) -> str:
    maximum = max(values.values())
    leaders = [
        label
        for label, value in values.items()
        if math.isclose(value, maximum, abs_tol=tolerance)
    ]
    return leaders[0] if len(leaders) == 1 else ""


def build_action_distribution_summary(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_key = {
        (
            clean(row["cohort"]),
            clean(row["roomId"]),
            clean(row["participantId"]),
            clean(row["gridId"]),
            clean(row["action"]),
        ): row
        for row in rows
    }
    player_keys = sorted(
        {
            (
                clean(row["cohort"]),
                clean(row["roomId"]),
                clean(row["participantId"]),
            )
            for row in rows
        }
    )
    room_keys = sorted({key[:2] for key in player_keys})
    result: list[dict[str, Any]] = []
    for action in ACTIONS:
        valid_rows = [
            row
            for row in rows
            if row["action"] == action
            and int(row["teamActionCount"]) > 0
        ]
        shares = [
            float(row["withinTeamActionShare"]) for row in valid_rows
        ]
        top_shares: list[float] = []
        effective_counts: list[float] = []
        team_tasks_with_action = 0
        for room_key in room_keys:
            for grid_id in GRID_IDS:
                candidates = [
                    by_key[
                        player_key + (grid_id, action)
                    ]
                    for player_key in player_keys
                    if player_key[:2] == room_key
                ]
                if not candidates or int(candidates[0]["teamActionCount"]) == 0:
                    continue
                team_tasks_with_action += 1
                task_shares = [
                    float(row["withinTeamActionShare"])
                    for row in candidates
                ]
                top_shares.append(max(task_shares))
                effective_counts.append(
                    effective_contributors(task_shares)
                )

        raw_grid4: list[float] = []
        raw_grid5: list[float] = []
        adjusted_grid4: list[float] = []
        adjusted_grid5: list[float] = []
        paired_players = 0
        for player_key in player_keys:
            left = by_key[player_key + ("4", action)]
            right = by_key[player_key + ("5", action)]
            if (
                int(left["teamActionCount"]) == 0
                or int(right["teamActionCount"]) == 0
            ):
                continue
            paired_players += 1
            raw_grid4.append(float(left["withinTeamActionShare"]))
            raw_grid5.append(float(right["withinTeamActionShare"]))
            adjusted_grid4.append(
                float(left["excessShareOverWorkload"])
            )
            adjusted_grid5.append(
                float(right["excessShareOverWorkload"])
            )

        raw_same = 0
        raw_eligible = 0
        adjusted_same = 0
        adjusted_eligible = 0
        for room_key in room_keys:
            raw_leaders: list[str] = []
            adjusted_leaders: list[str] = []
            for grid_id in GRID_IDS:
                player_rows = [
                    (
                        player_key[2],
                        by_key[player_key + (grid_id, action)],
                    )
                    for player_key in player_keys
                    if player_key[:2] == room_key
                ]
                if int(player_rows[0][1]["teamActionCount"]) == 0:
                    raw_leaders.append("")
                    adjusted_leaders.append("")
                    continue
                raw_leaders.append(
                    unique_maximum_label(
                        {
                            participant: float(row["playerActionCount"])
                            for participant, row in player_rows
                        }
                    )
                )
                adjusted_leaders.append(
                    unique_maximum_label(
                        {
                            participant: float(
                                row["excessShareOverWorkload"]
                            )
                            for participant, row in player_rows
                        }
                    )
                )
            if all(raw_leaders):
                raw_eligible += 1
                raw_same += raw_leaders[0] == raw_leaders[1]
            if all(adjusted_leaders):
                adjusted_eligible += 1
                adjusted_same += (
                    adjusted_leaders[0] == adjusted_leaders[1]
                )

        result.append(
            {
                "action": action,
                "actionLabel": ACTION_LABELS[action],
                "totalEvents": sum(
                    int(row["playerActionCount"])
                    for row in rows
                    if row["action"] == action
                ),
                "teamTasksWithAction": team_tasks_with_action,
                "playerTaskShares": len(shares),
                "playerShareMean": float(np.mean(shares)),
                "playerShareQ1": quantile(shares, 0.25),
                "playerShareMedian": quantile(shares, 0.5),
                "playerShareQ3": quantile(shares, 0.75),
                "topContributorShareQ1": quantile(top_shares, 0.25),
                "topContributorShareMedian": quantile(
                    top_shares, 0.5
                ),
                "topContributorShareQ3": quantile(top_shares, 0.75),
                "effectiveContributorsQ1": quantile(
                    effective_counts, 0.25
                ),
                "effectiveContributorsMedian": quantile(
                    effective_counts, 0.5
                ),
                "effectiveContributorsQ3": quantile(
                    effective_counts, 0.75
                ),
                "pairedPlayersForCorrelation": paired_players,
                "rawShareSpearmanGrid4Grid5": safe_spearman(
                    raw_grid4, raw_grid5
                ),
                "adjustedShareSpearmanGrid4Grid5": safe_spearman(
                    adjusted_grid4, adjusted_grid5
                ),
                "sameRawLeaderRooms": raw_same,
                "rawLeaderEligibleRooms": raw_eligible,
                "sameAdjustedLeaderRooms": adjusted_same,
                "adjustedLeaderEligibleRooms": adjusted_eligible,
            }
        )
    return result


def parse_role_json(value: Any) -> tuple[str, ...]:
    parsed = json.loads(clean(value))
    if not isinstance(parsed, list) or not all(
        isinstance(role, str) for role in parsed
    ):
        raise ValueError("Role-set JSON must be a list of strings")
    return tuple(parsed)


def profile_vector(
    row: Mapping[str, Any],
    roles: Sequence[str],
    metric: str = "adjustedResidual",
) -> list[float]:
    return [
        float(row[profile_field(role, metric)])
        for role in roles
    ]


def build_player_persistence_rows(
    data: TeamRoleData,
    atomic_rows: Sequence[Mapping[str, Any]],
    family_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    atomic = {
        (
            clean(row["cohort"]),
            clean(row["roomId"]),
            clean(row["participantId"]),
            clean(row["gridId"]),
        ): row
        for row in atomic_rows
    }
    family = {
        (
            clean(row["cohort"]),
            clean(row["roomId"]),
            clean(row["participantId"]),
            clean(row["gridId"]),
        ): row
        for row in family_rows
    }
    result: list[dict[str, Any]] = []
    for player in data.players:
        base = player.key
        a4 = atomic[base + ("4",)]
        a5 = atomic[base + ("5",)]
        f4 = family[base + ("4",)]
        f5 = family[base + ("5",)]
        first_grid = (
            "4"
            if int(a4["chronologicalTaskPosition"]) == 1
            else "5"
        )
        second_grid = "5" if first_grid == "4" else "4"
        set4 = set(parse_role_json(a4["specializedRolesJson"]))
        set5 = set(parse_role_json(a5["specializedRolesJson"]))
        family_set4 = set(parse_role_json(f4["specializedRolesJson"]))
        family_set5 = set(parse_role_json(f5["specializedRolesJson"]))
        atomic_dominant_same = (
            clean(a4["dominantRole"]) == clean(a5["dominantRole"])
        )
        family_dominant_same = (
            clean(f4["dominantRole"]) == clean(f5["dominantRole"])
        )
        dominant_atomic = clean(a4["dominantRole"])
        dominant_family = clean(f4["dominantRole"])
        result.append(
            {
                "cohort": player.cohort,
                "studyId": player.study_id,
                "roomId": player.room_id,
                "participantId": player.participant_id,
                "playerSlot": player.player_slot,
                "firstGrid": first_grid,
                "secondGrid": second_grid,
                "grid4AtomicDominantRole": dominant_atomic,
                "grid5AtomicDominantRole": clean(a5["dominantRole"]),
                "sameAtomicDominantRole": atomic_dominant_same,
                "sameStrongAtomicDominantRole": (
                    atomic_dominant_same
                    and dominant_atomic in set4
                    and dominant_atomic in set5
                ),
                "atomicProfileCosineSimilarity": cosine_similarity(
                    profile_vector(a4, ATOMIC_ROLES),
                    profile_vector(a5, ATOMIC_ROLES),
                ),
                "grid4SpecializedAtomicRolesJson": json.dumps(
                    sorted(set4), separators=(",", ":")
                ),
                "grid5SpecializedAtomicRolesJson": json.dumps(
                    sorted(set5), separators=(",", ":")
                ),
                "persistentAtomicRolesJson": json.dumps(
                    sorted(set4 & set5), separators=(",", ":")
                ),
                "everAtomicRolesJson": json.dumps(
                    sorted(set4 | set5), separators=(",", ":")
                ),
                "persistentAtomicRoleCount": len(set4 & set5),
                "everAtomicRoleCount": len(set4 | set5),
                "sameNonemptyAtomicRoleSet": bool(set4) and set4 == set5,
                "grid4FamilyDominantRole": dominant_family,
                "grid5FamilyDominantRole": clean(f5["dominantRole"]),
                "sameFamilyDominantRole": family_dominant_same,
                "sameStrongFamilyDominantRole": (
                    family_dominant_same
                    and dominant_family in family_set4
                    and dominant_family in family_set5
                ),
                "familyProfileCosineSimilarity": cosine_similarity(
                    profile_vector(f4, ROLE_FAMILIES),
                    profile_vector(f5, ROLE_FAMILIES),
                ),
                "grid4SpecializedFamilyRolesJson": json.dumps(
                    sorted(family_set4), separators=(",", ":")
                ),
                "grid5SpecializedFamilyRolesJson": json.dumps(
                    sorted(family_set5), separators=(",", ":")
                ),
                "persistentFamilyRolesJson": json.dumps(
                    sorted(family_set4 & family_set5),
                    separators=(",", ":"),
                ),
                "everFamilyRolesJson": json.dumps(
                    sorted(family_set4 | family_set5),
                    separators=(",", ":"),
                ),
                "persistentFamilyRoleCount": len(
                    family_set4 & family_set5
                ),
                "everFamilyRoleCount": len(family_set4 | family_set5),
                "sameNonemptyFamilyRoleSet": (
                    bool(family_set4) and family_set4 == family_set5
                ),
            }
        )
    return result


def specialized_roles_for_threshold(
    row: Mapping[str, Any],
    roles: Sequence[str],
    rca_threshold: float,
) -> tuple[str, ...]:
    return tuple(
        role
        for role in roles
        if int(row[profile_field(role, "count")])
        >= PRIMARY_MINIMUM_COUNT
        and float(row[profile_field(role, "rca")]) >= rca_threshold
        and float(row[profile_field(role, "adjustedResidual")])
        >= PRIMARY_RESIDUAL_THRESHOLD
    )


def breadth_distribution_rows(
    atomic_rows: Sequence[Mapping[str, Any]],
    family_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for taxonomy, roles, rows in (
        ("atomic", ATOMIC_ROLES, atomic_rows),
        ("family", ROLE_FAMILIES, family_rows),
    ):
        by_player: dict[
            tuple[str, str, str], dict[str, Mapping[str, Any]]
        ] = defaultdict(dict)
        for row in rows:
            key = (
                clean(row["cohort"]),
                clean(row["roomId"]),
                clean(row["participantId"]),
            )
            by_player[key][clean(row["gridId"])] = row

        coverage_counts = Counter(
            int(row["activeRoleCount"]) for row in rows
        )
        for count in range(len(roles) + 1):
            frequency = coverage_counts[count]
            result.append(
                {
                    "taxonomy": taxonomy,
                    "measure": "behavioral_coverage_per_task",
                    "rcaThreshold": "",
                    "minimumCount": 1,
                    "residualThreshold": "",
                    "roleCount": count,
                    "units": len(rows),
                    "frequency": frequency,
                    "percent": frequency / len(rows) * 100,
                }
            )

        for threshold in SENSITIVITY_RCA_THRESHOLDS:
            task_sets = {
                (
                    clean(row["cohort"]),
                    clean(row["roomId"]),
                    clean(row["participantId"]),
                    clean(row["gridId"]),
                ): set(
                    specialized_roles_for_threshold(
                        row, roles, threshold
                    )
                )
                for row in rows
            }
            task_counts = Counter(len(value) for value in task_sets.values())
            union_counts: Counter[int] = Counter()
            intersection_counts: Counter[int] = Counter()
            for player_key in by_player:
                left = task_sets[player_key + ("4",)]
                right = task_sets[player_key + ("5",)]
                union_counts[len(left | right)] += 1
                intersection_counts[len(left & right)] += 1
            for measure, units, distribution in (
                ("strong_specialization_per_task", len(rows), task_counts),
                (
                    "strong_specialization_ever_across_tasks",
                    len(by_player),
                    union_counts,
                ),
                (
                    "strong_specialization_persistent_across_tasks",
                    len(by_player),
                    intersection_counts,
                ),
            ):
                for count in range(len(roles) + 1):
                    frequency = distribution[count]
                    result.append(
                        {
                            "taxonomy": taxonomy,
                            "measure": measure,
                            "rcaThreshold": threshold,
                            "minimumCount": PRIMARY_MINIMUM_COUNT,
                            "residualThreshold": (
                                PRIMARY_RESIDUAL_THRESHOLD
                            ),
                            "roleCount": count,
                            "units": units,
                            "frequency": frequency,
                            "percent": frequency / units * 100,
                        }
                    )
    return result


def cramers_v(table: Sequence[Sequence[float]]) -> float:
    matrix = np.asarray(table, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) < 2:
        raise ValueError("Cramer's V requires a two-dimensional table")
    if np.any(matrix < 0):
        raise ValueError("Cramer's V counts cannot be negative")
    nonzero_columns = matrix.sum(axis=0) > 0
    matrix = matrix[:, nonzero_columns]
    total = float(matrix.sum())
    if total <= 0 or min(matrix.shape) < 2:
        return 0.0
    row_totals = matrix.sum(axis=1, keepdims=True)
    column_totals = matrix.sum(axis=0, keepdims=True)
    expected = row_totals @ column_totals / total
    chi_square = float(
        np.sum(
            np.divide(
                (matrix - expected) ** 2,
                expected,
                out=np.zeros_like(expected),
                where=expected > 0,
            )
        )
    )
    denominator = total * min(matrix.shape[0] - 1, matrix.shape[1] - 1)
    return math.sqrt(chi_square / denominator) if denominator else 0.0


def build_team_division_rows(
    data: TeamRoleData,
) -> list[dict[str, Any]]:
    rooms = sorted({player.room_key for player in data.players})
    players_by_room = {
        room: sorted(
            (
                player
                for player in data.players
                if player.room_key == room
            ),
            key=lambda player: player.player_slot,
        )
        for room in rooms
    }
    result: list[dict[str, Any]] = []
    for taxonomy, roles, counts in (
        ("atomic", ATOMIC_ROLES, data.atomic_counts),
        ("family", ROLE_FAMILIES, data.family_counts),
    ):
        for room in rooms:
            for grid_id in GRID_IDS:
                table = [
                    [
                        counts[(player, grid_id, role)]
                        for role in roles
                    ]
                    for player in players_by_room[room]
                ]
                result.append(
                    {
                        "taxonomy": taxonomy,
                        "cohort": room[0],
                        "roomId": room[1],
                        "gridId": grid_id,
                        "gridName": data.grid_names[grid_id],
                        "chronologicalTaskPosition": grid_position(
                            data, players_by_room[room][0], grid_id
                        ),
                        "productiveActionCount": int(
                            np.asarray(table).sum()
                        ),
                        "cramersV": cramers_v(table),
                    }
                )
    return result


def build_team_division_summary(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for taxonomy in ("atomic", "family"):
        selected = [row for row in rows if row["taxonomy"] == taxonomy]
        for scope in ("combined", "grid4", "grid5"):
            values = [
                float(row["cramersV"])
                for row in selected
                if scope == "combined"
                or clean(row["gridId"]) == scope[-1]
            ]
            result.append(
                {
                    "taxonomy": taxonomy,
                    "scope": scope,
                    "nTeamTasks": len(values),
                    "mean": float(np.mean(values)),
                    "sampleSd": sample_sd(values),
                    "q1": quantile(values, 0.25),
                    "median": quantile(values, 0.5),
                    "q3": quantile(values, 0.75),
                    "min": min(values),
                    "max": max(values),
                }
            )
        by_room: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        for row in selected:
            by_room[
                (clean(row["cohort"]), clean(row["roomId"]))
            ][clean(row["gridId"])] = float(row["cramersV"])
        differences = [
            values["5"] - values["4"] for values in by_room.values()
        ]
        result.append(
            {
                "taxonomy": taxonomy,
                "scope": "paired_grid5_minus_grid4",
                "nTeamTasks": len(differences),
                "mean": float(np.mean(differences)),
                "sampleSd": sample_sd(differences),
                "q1": quantile(differences, 0.25),
                "median": quantile(differences, 0.5),
                "q3": quantile(differences, 0.75),
                "min": min(differences),
                "max": max(differences),
            }
        )
    return result


@dataclass
class StabilityAnalysis:
    summary_row: dict[str, Any]
    role_rows: list[dict[str, Any]]
    transition_rows: list[dict[str, Any]]
    observed_cosines: np.ndarray
    null_cosines: np.ndarray
    null_agreements: np.ndarray


def row_cluster_bootstrap_correlations(
    grid4: np.ndarray,
    grid5: np.ndarray,
    bootstrap_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized room-cluster bootstrap Pearson correlations."""

    replicates = bootstrap_indices.shape[0]
    role_count = grid4.shape[2]
    lower = np.empty(role_count)
    upper = np.empty(role_count)
    for role_index in range(role_count):
        left = grid4[:, :, role_index][bootstrap_indices].reshape(
            replicates, -1
        )
        right = grid5[:, :, role_index][bootstrap_indices].reshape(
            replicates, -1
        )
        left_centered = left - left.mean(axis=1, keepdims=True)
        right_centered = right - right.mean(axis=1, keepdims=True)
        numerator = np.sum(left_centered * right_centered, axis=1)
        denominator = np.sqrt(
            np.sum(left_centered**2, axis=1)
            * np.sum(right_centered**2, axis=1)
        )
        correlations = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 0,
        )
        lower[role_index], upper[role_index] = np.quantile(
            correlations, [0.025, 0.975]
        )
    return lower, upper


def matrix_cosine_rows(
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    numerator = np.sum(left * right, axis=-1)
    denominator = np.linalg.norm(left, axis=-1) * np.linalg.norm(
        right, axis=-1
    )
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )


def cohen_kappa_from_labels(
    left: np.ndarray,
    right: np.ndarray,
    category_count: int,
) -> tuple[float, float]:
    observed = float(np.mean(left == right))
    expected = sum(
        float(np.mean(left == index)) * float(np.mean(right == index))
        for index in range(category_count)
    )
    kappa = (
        (observed - expected) / (1.0 - expected)
        if expected < 1.0
        else 0.0
    )
    return expected, kappa


def analyze_role_stability(
    data: TeamRoleData,
    profile_rows: Sequence[Mapping[str, Any]],
    taxonomy: str,
    permutations: int,
    bootstraps: int,
    seed: int,
) -> StabilityAnalysis:
    if taxonomy == "atomic":
        roles = ATOMIC_ROLES
    elif taxonomy == "family":
        roles = ROLE_FAMILIES
    else:
        raise ValueError(f"Unknown taxonomy {taxonomy!r}")

    room_keys = sorted({player.room_key for player in data.players})
    players_by_room = {
        room: sorted(
            (
                player
                for player in data.players
                if player.room_key == room
            ),
            key=lambda player: player.player_slot,
        )
        for room in room_keys
    }
    profile = {
        (
            clean(row["cohort"]),
            clean(row["roomId"]),
            clean(row["participantId"]),
            clean(row["gridId"]),
        ): row
        for row in profile_rows
    }
    room_count = len(room_keys)
    role_count = len(roles)
    grid4 = np.empty((room_count, 4, role_count))
    grid5 = np.empty((room_count, 4, role_count))
    dominant4 = np.empty((room_count, 4), dtype=int)
    dominant5 = np.empty((room_count, 4), dtype=int)
    first_dominant = np.empty((room_count, 4), dtype=int)
    second_dominant = np.empty((room_count, 4), dtype=int)
    first_grid_by_room: dict[tuple[str, str], str] = {}
    role_lookup = {role: index for index, role in enumerate(roles)}
    for room_index, room in enumerate(room_keys):
        players = players_by_room[room]
        first_grid = (
            "4"
            if data.task_windows[room + ("4",)].start_ms
            < data.task_windows[room + ("5",)].start_ms
            else "5"
        )
        first_grid_by_room[room] = first_grid
        for player_index, player in enumerate(players):
            left = profile[player.key + ("4",)]
            right = profile[player.key + ("5",)]
            grid4[room_index, player_index] = profile_vector(
                left, roles
            )
            grid5[room_index, player_index] = profile_vector(
                right, roles
            )
            dominant4[room_index, player_index] = role_lookup[
                clean(left["dominantRole"])
            ]
            dominant5[room_index, player_index] = role_lookup[
                clean(right["dominantRole"])
            ]
            if first_grid == "4":
                first_dominant[room_index, player_index] = dominant4[
                    room_index, player_index
                ]
                second_dominant[room_index, player_index] = dominant5[
                    room_index, player_index
                ]
            else:
                first_dominant[room_index, player_index] = dominant5[
                    room_index, player_index
                ]
                second_dominant[room_index, player_index] = dominant4[
                    room_index, player_index
                ]

    observed_cosines = matrix_cosine_rows(grid4, grid5)
    observed_mean_cosine = float(np.mean(observed_cosines))
    observed_agreement = dominant4 == dominant5
    observed_agreement_count = int(np.sum(observed_agreement))
    observed_agreement_rate = float(np.mean(observed_agreement))
    marginal_chance, kappa = cohen_kappa_from_labels(
        dominant4.ravel(), dominant5.ravel(), role_count
    )

    rng = np.random.default_rng(seed)
    null_cosines = np.empty(permutations)
    null_agreements = np.empty(permutations)
    for iteration in range(permutations):
        permutations_by_room = np.argsort(
            rng.random((room_count, 4)), axis=1
        )
        permuted5 = np.take_along_axis(
            grid5,
            permutations_by_room[:, :, np.newaxis],
            axis=1,
        )
        permuted_dominant5 = np.take_along_axis(
            dominant5,
            permutations_by_room,
            axis=1,
        )
        null_cosines[iteration] = float(
            np.mean(matrix_cosine_rows(grid4, permuted5))
        )
        null_agreements[iteration] = float(
            np.mean(dominant4 == permuted_dominant5)
        )

    slot_null_cosines = np.empty(permutations)
    cohort_room_indices = {
        cohort: np.asarray(
            [
                index
                for index, room in enumerate(room_keys)
                if room[0] == cohort
            ],
            dtype=int,
        )
        for cohort in sorted({room[0] for room in room_keys})
    }
    for iteration in range(permutations):
        permuted5 = np.empty_like(grid5)
        for indices in cohort_room_indices.values():
            for slot_index in range(4):
                source_indices = rng.permutation(indices)
                permuted5[indices, slot_index, :] = grid5[
                    source_indices, slot_index, :
                ]
        slot_null_cosines[iteration] = float(
            np.mean(matrix_cosine_rows(grid4, permuted5))
        )

    bootstrap_indices = rng.integers(
        0, room_count, size=(bootstraps, room_count)
    )
    room_cosines = observed_cosines.mean(axis=1)
    room_agreements = observed_agreement.mean(axis=1)
    bootstrap_cosines = room_cosines[bootstrap_indices].mean(axis=1)
    bootstrap_agreements = room_agreements[
        bootstrap_indices
    ].mean(axis=1)
    cosine_ci = np.quantile(bootstrap_cosines, [0.025, 0.975])
    agreement_ci = np.quantile(
        bootstrap_agreements, [0.025, 0.975]
    )
    correlation_ci_low, correlation_ci_high = (
        row_cluster_bootstrap_correlations(
            grid4, grid5, bootstrap_indices
        )
    )

    role_rows: list[dict[str, Any]] = []
    for role_index, role in enumerate(roles):
        left = grid4[:, :, role_index].ravel()
        right = grid5[:, :, role_index].ravel()
        grid4_count = int(np.sum(dominant4 == role_index))
        grid5_count = int(np.sum(dominant5 == role_index))
        retained = int(
            np.sum(
                (dominant4 == role_index)
                & (dominant5 == role_index)
            )
        )
        role_rows.append(
            {
                "taxonomy": taxonomy,
                "role": role,
                "roleLabel": ROLE_LABELS[role],
                "nPlayers": left.size,
                "pearsonGrid4Grid5": safe_pearson(left, right),
                "pearsonRoomBootstrapCiLow": (
                    correlation_ci_low[role_index]
                ),
                "pearsonRoomBootstrapCiHigh": (
                    correlation_ci_high[role_index]
                ),
                "spearmanGrid4Grid5": safe_spearman(left, right),
                "grid4DominantPlayers": grid4_count,
                "grid5DominantPlayers": grid5_count,
                "retainedDominantPlayers": retained,
                "retentionPercentOfGrid4Dominant": (
                    retained / grid4_count * 100
                    if grid4_count
                    else 0.0
                ),
            }
        )

    transition_rows: list[dict[str, Any]] = []
    for direction, left, right in (
        ("grid4_to_grid5", dominant4, dominant5),
        ("first_to_second", first_dominant, second_dominant),
    ):
        matrix = np.zeros((role_count, role_count), dtype=int)
        for source, destination in zip(left.ravel(), right.ravel()):
            matrix[source, destination] += 1
        for source_index, source in enumerate(roles):
            row_total = int(matrix[source_index].sum())
            for destination_index, destination in enumerate(roles):
                count = int(matrix[source_index, destination_index])
                transition_rows.append(
                    {
                        "taxonomy": taxonomy,
                        "direction": direction,
                        "fromRole": source,
                        "fromRoleLabel": ROLE_LABELS[source],
                        "toRole": destination,
                        "toRoleLabel": ROLE_LABELS[destination],
                        "count": count,
                        "rowPercent": (
                            count / row_total * 100
                            if row_total
                            else 0.0
                        ),
                    }
                )

    summary_row = {
        "taxonomy": taxonomy,
        "nRooms": room_count,
        "nPlayers": room_count * 4,
        "observedMeanCosine": observed_mean_cosine,
        "roomBootstrapCosineCiLow": cosine_ci[0],
        "roomBootstrapCosineCiHigh": cosine_ci[1],
        "withinTeamPermutationNullCosineMean": float(
            np.mean(null_cosines)
        ),
        "withinTeamPermutationNullCosineQ025": quantile(
            null_cosines, 0.025
        ),
        "withinTeamPermutationNullCosineQ975": quantile(
            null_cosines, 0.975
        ),
        "withinTeamPermutationCosineP": (
            1 + int(np.sum(null_cosines >= observed_mean_cosine))
        )
        / (permutations + 1),
        "slotPreservingNullCosineMean": float(
            np.mean(slot_null_cosines)
        ),
        "slotPreservingNullCosineQ025": quantile(
            slot_null_cosines, 0.025
        ),
        "slotPreservingNullCosineQ975": quantile(
            slot_null_cosines, 0.975
        ),
        "slotPreservingCosineP": (
            1
            + int(
                np.sum(slot_null_cosines >= observed_mean_cosine)
            )
        )
        / (permutations + 1),
        "observedDominantAgreementCount": observed_agreement_count,
        "observedDominantAgreementPercent": (
            observed_agreement_rate * 100
        ),
        "roomBootstrapAgreementCiLowPercent": (
            agreement_ci[0] * 100
        ),
        "roomBootstrapAgreementCiHighPercent": (
            agreement_ci[1] * 100
        ),
        "marginalChanceAgreementPercent": marginal_chance * 100,
        "cohenKappa": kappa,
        "withinTeamPermutationNullAgreementMeanPercent": (
            float(np.mean(null_agreements)) * 100
        ),
        "withinTeamPermutationNullAgreementQ025Percent": (
            quantile(null_agreements, 0.025) * 100
        ),
        "withinTeamPermutationNullAgreementQ975Percent": (
            quantile(null_agreements, 0.975) * 100
        ),
        "withinTeamPermutationAgreementP": (
            1
            + int(
                np.sum(
                    null_agreements >= observed_agreement_rate
                )
            )
        )
        / (permutations + 1),
        "permutations": permutations,
        "bootstraps": bootstraps,
        "seed": seed,
    }
    return StabilityAnalysis(
        summary_row=summary_row,
        role_rows=role_rows,
        transition_rows=transition_rows,
        observed_cosines=observed_cosines.ravel(),
        null_cosines=null_cosines,
        null_agreements=null_agreements,
    )


def build_role_item_rows(
    data: TeamRoleData,
) -> list[dict[str, Any]]:
    keys = sorted(
        set(data.role_item_events) | set(data.role_item_units),
        key=lambda key: (
            ATOMIC_ROLES.index(key[0]),
            key[1],
            ACTIONS.index(key[2]),
        ),
    )
    return [
        {
            "atomicRole": role,
            "atomicRoleLabel": ROLE_LABELS[role],
            "itemName": item_name,
            "action": action,
            "eventsContainingItem": data.role_item_events[key],
            "itemUnits": data.role_item_units[key],
        }
        for key in keys
        for role, item_name, action in [key]
    ]


def build_classification_audit_rows(
    data: TeamRoleData,
) -> list[dict[str, Any]]:
    return [
        {
            "action": action,
            "payloadVariant": payload,
            "atomicRole": atomic,
            "roleFamily": family,
            "eventCount": count,
        }
        for (action, payload, atomic, family), count in sorted(
            data.classification_counts.items()
        )
    ]


def save_figure(figure: plt.Figure, base_path: Path) -> None:
    figure.savefig(
        base_path.with_suffix(".png"),
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        base_path.with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def add_panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.12,
        1.06,
        label,
        transform=axis.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
    )


def plot_within_team_action_shares(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    seed: int,
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(13.5, 8.0))
    rng = np.random.default_rng(seed)
    for index, (axis, action) in enumerate(
        zip(axes.ravel(), ACTIONS)
    ):
        values_by_grid = [
            [
                float(row["withinTeamActionShare"]) * 100
                for row in rows
                if row["action"] == action
                and clean(row["gridId"]) == grid_id
                and int(row["teamActionCount"]) > 0
            ]
            for grid_id in GRID_IDS
        ]
        box = axis.boxplot(
            values_by_grid,
            positions=[1, 2],
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#222222", "linewidth": 1.5},
            whiskerprops={"color": "#555555"},
            capprops={"color": "#555555"},
        )
        for patch, color in zip(
            box["boxes"], ("#9ecae1", "#fdae6b")
        ):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
            patch.set_edgecolor("#555555")
        for position, values, color in zip(
            [1, 2],
            values_by_grid,
            ("#2f6f9f", "#d66b0d"),
        ):
            jitter = rng.normal(0, 0.055, len(values))
            axis.scatter(
                position + jitter,
                values,
                s=8,
                alpha=0.22,
                color=color,
                linewidths=0,
                rasterized=True,
            )
        axis.axhline(
            25,
            color="#333333",
            linestyle="--",
            linewidth=1,
            alpha=0.7,
        )
        axis.set_title(ACTION_LABELS[action], loc="left")
        axis.set_xticks([1, 2], ["Grid 4", "Grid 5"])
        axis.set_ylabel("Player share of team action (%)")
        axis.grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.7)
        if action == "cooking_cancel":
            axis.text(
                0.98,
                0.97,
                "Sparse rework diagnostic",
                ha="right",
                va="top",
                transform=axis.transAxes,
                fontsize=8.5,
                color="#555555",
            )
        add_panel_label(axis, chr(ord("A") + index))
    axes.ravel()[-1].axis("off")
    figure.suptitle(
        "Within-team distribution of the five logged actions",
        fontsize=16,
        fontweight="bold",
        x=0.07,
        ha="left",
    )
    figure.text(
        0.07,
        0.925,
        (
            "Each point is one player-task; the dashed line is equal "
            "four-way contribution (25%)."
        ),
        fontsize=10,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    save_figure(figure, output_path)


def plot_atomic_role_persistence(
    rows: Sequence[Mapping[str, Any]],
    role_stability_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    seed: int,
) -> None:
    profile = {
        (
            clean(row["cohort"]),
            clean(row["roomId"]),
            clean(row["participantId"]),
            clean(row["gridId"]),
        ): row
        for row in rows
    }
    player_keys = sorted({key[:3] for key in profile})
    stability = {
        clean(row["role"]): row
        for row in role_stability_rows
        if row["taxonomy"] == "atomic"
    }
    figure, axes = plt.subplots(2, 3, figsize=(13.5, 8.6))
    rng = np.random.default_rng(seed)
    for index, (axis, role) in enumerate(
        zip(axes.ravel(), ATOMIC_ROLES)
    ):
        left = np.asarray(
            [
                float(
                    profile[key + ("4",)][
                        profile_field(role, "adjustedResidual")
                    ]
                )
                for key in player_keys
            ]
        )
        right = np.asarray(
            [
                float(
                    profile[key + ("5",)][
                        profile_field(role, "adjustedResidual")
                    ]
                )
                for key in player_keys
            ]
        )
        jitter_x = rng.normal(0, 0.018, left.size)
        jitter_y = rng.normal(0, 0.018, right.size)
        limit = max(
            abs(float(np.min(left))),
            abs(float(np.max(left))),
            abs(float(np.min(right))),
            abs(float(np.max(right))),
        )
        limit = math.ceil((limit + 0.25) * 2) / 2
        axis.scatter(
            left + jitter_x,
            right + jitter_y,
            s=18,
            alpha=0.5,
            color=ROLE_COLORS[role],
            edgecolors="none",
        )
        axis.plot(
            [-limit, limit],
            [-limit, limit],
            color="#333333",
            linestyle="--",
            linewidth=1,
        )
        axis.axhline(0, color="#bbbbbb", linewidth=0.7)
        axis.axvline(0, color="#bbbbbb", linewidth=0.7)
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(ROLE_LABELS[role], loc="left")
        axis.set_xlabel("Grid 4 adjusted specialization")
        axis.set_ylabel("Grid 5 adjusted specialization")
        stats = stability[role]
        axis.text(
            0.04,
            0.96,
            (
                f"r = {float(stats['pearsonGrid4Grid5']):.2f}\n"
                "95% room CI "
                f"[{float(stats['pearsonRoomBootstrapCiLow']):.2f}, "
                f"{float(stats['pearsonRoomBootstrapCiHigh']):.2f}]"
            ),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            bbox={
                "facecolor": "white",
                "alpha": 0.78,
                "edgecolor": "none",
                "pad": 2,
            },
        )
        axis.grid(color="#eeeeee", linewidth=0.6)
        add_panel_label(axis, chr(ord("A") + index))
    figure.suptitle(
        "Player role specialization persists across layouts",
        fontsize=16,
        fontweight="bold",
        x=0.06,
        ha="left",
    )
    figure.text(
        0.06,
        0.935,
        (
            "Adjusted residuals compare observed actions with the count "
            "expected from each player's total workload."
        ),
        fontsize=10,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    save_figure(figure, output_path)


def transition_matrix_from_rows(
    rows: Sequence[Mapping[str, Any]],
    taxonomy: str,
    roles: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    selected = [
        row
        for row in rows
        if row["taxonomy"] == taxonomy
        and row["direction"] == "grid4_to_grid5"
    ]
    counts = np.zeros((len(roles), len(roles)), dtype=int)
    percentages = np.zeros_like(counts, dtype=float)
    lookup = {role: index for index, role in enumerate(roles)}
    for row in selected:
        source = lookup[clean(row["fromRole"])]
        destination = lookup[clean(row["toRole"])]
        counts[source, destination] = int(row["count"])
        percentages[source, destination] = float(row["rowPercent"])
    return counts, percentages


def plot_role_transitions(
    transition_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(14.5, 6.3),
        gridspec_kw={"width_ratios": [1.35, 0.9]},
    )
    for index, (axis, taxonomy, roles, title) in enumerate(
        (
            (
                axes[0],
                "atomic",
                ATOMIC_ROLES,
                "Six atomic roles",
            ),
            (
                axes[1],
                "family",
                ROLE_FAMILIES,
                "Three coarse families",
            ),
        )
    ):
        counts, percentages = transition_matrix_from_rows(
            transition_rows, taxonomy, roles
        )
        image = axis.imshow(
            percentages,
            cmap="Blues",
            vmin=0,
            vmax=max(75, float(np.max(percentages))),
            aspect="equal",
        )
        for row_index in range(len(roles)):
            for column_index in range(len(roles)):
                value = percentages[row_index, column_index]
                axis.text(
                    column_index,
                    row_index,
                    f"{counts[row_index, column_index]}\n{value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if value >= 45 else "#222222",
                )
        labels = [ROLE_SHORT_LABELS[role] for role in roles]
        axis.set_xticks(range(len(roles)), labels, rotation=35, ha="right")
        axis.set_yticks(range(len(roles)), labels)
        axis.set_xlabel("Grid 5 dominant role")
        axis.set_ylabel("Grid 4 dominant role")
        axis.set_title(title, loc="left", fontweight="bold")
        add_panel_label(axis, chr(ord("A") + index))
        figure.colorbar(
            image,
            ax=axis,
            fraction=0.046,
            pad=0.04,
            label="Row percentage",
        )
    figure.suptitle(
        "Dominant-role transitions across the two layouts",
        fontsize=16,
        fontweight="bold",
        x=0.06,
        ha="left",
    )
    figure.text(
        0.06,
        0.925,
        (
            "Cells show player counts and percentages conditional on the "
            "Grid 4 role. Diagonal cells indicate persistence."
        ),
        fontsize=10,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    save_figure(figure, output_path)


def breadth_values(
    rows: Sequence[Mapping[str, Any]],
    measure: str,
    threshold: float | None,
) -> list[Mapping[str, Any]]:
    return sorted(
        (
            row
            for row in rows
            if row["taxonomy"] == "atomic"
            and row["measure"] == measure
            and (
                threshold is None
                or math.isclose(float(row["rcaThreshold"]), threshold)
            )
        ),
        key=lambda row: int(row["roleCount"]),
    )


def draw_breadth_bars(
    axis: plt.Axes,
    selected: Sequence[Mapping[str, Any]],
    color: str,
    title: str,
) -> None:
    counts = [int(row["roleCount"]) for row in selected]
    percents = [float(row["percent"]) for row in selected]
    bars = axis.bar(counts, percents, color=color, alpha=0.82)
    for bar, row in zip(bars, selected):
        frequency = int(row["frequency"])
        if frequency:
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                str(frequency),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axis.set_title(title, loc="left")
    axis.set_xlabel("Number of roles")
    axis.set_ylabel("Players or player-tasks (%)")
    axis.set_xticks(counts)
    axis.set_ylim(0, max(percents + [1]) * 1.18)
    axis.grid(axis="y", color="#dddddd", linewidth=0.7)


def plot_role_breadth(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    coverage = breadth_values(
        rows, "behavioral_coverage_per_task", None
    )
    per_task = breadth_values(
        rows, "strong_specialization_per_task", 1.25
    )
    ever = breadth_values(
        rows, "strong_specialization_ever_across_tasks", 1.25
    )
    persistent = breadth_values(
        rows,
        "strong_specialization_persistent_across_tasks",
        1.25,
    )
    for index, (axis, selected, color, title) in enumerate(
        (
            (
                axes[0, 0],
                coverage,
                "#72b7b2",
                "Behavioral coverage per task",
            ),
            (
                axes[0, 1],
                per_task,
                "#4c78a8",
                "Strong specializations per task",
            ),
            (
                axes[1, 0],
                ever,
                "#f58518",
                "Distinct strong roles across either task",
            ),
            (
                axes[1, 1],
                persistent,
                "#b279a2",
                "Strong roles retained in both tasks",
            ),
        )
    ):
        draw_breadth_bars(axis, selected, color, title)
        add_panel_label(axis, chr(ord("A") + index))
    figure.suptitle(
        "Players participate broadly but specialize in fewer roles",
        fontsize=16,
        fontweight="bold",
        x=0.06,
        ha="left",
    )
    figure.text(
        0.06,
        0.925,
        (
            "Strong role: ≥5 actions, ≥1.25× workload-adjusted expectation, "
            "and adjusted residual ≥1.96."
        ),
        fontsize=10,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    save_figure(figure, output_path)


def plot_team_division_of_labor(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.8, 5.3))
    for index, (axis, taxonomy, title, color) in enumerate(
        (
            (
                axes[0],
                "atomic",
                "Six atomic roles",
                "#4c78a8",
            ),
            (
                axes[1],
                "family",
                "Three coarse families",
                "#e45756",
            ),
        )
    ):
        selected = [row for row in rows if row["taxonomy"] == taxonomy]
        by_room: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        for row in selected:
            by_room[
                (clean(row["cohort"]), clean(row["roomId"]))
            ][clean(row["gridId"])] = float(row["cramersV"])
        left = np.asarray([values["4"] for values in by_room.values()])
        right = np.asarray([values["5"] for values in by_room.values()])
        axis.scatter(
            left,
            right,
            color=color,
            alpha=0.68,
            s=30,
            edgecolors="white",
            linewidths=0.4,
        )
        limit = max(0.7, math.ceil(max(left.max(), right.max()) * 10) / 10)
        axis.plot(
            [0, limit],
            [0, limit],
            linestyle="--",
            color="#333333",
            linewidth=1,
        )
        axis.set_xlim(0, limit)
        axis.set_ylim(0, limit)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("Grid 4 Cramér's V")
        axis.set_ylabel("Grid 5 Cramér's V")
        axis.set_title(title, loc="left", fontweight="bold")
        axis.text(
            0.04,
            0.95,
            (
                f"Median all team-tasks = "
                f"{np.median(np.concatenate([left, right])):.3f}\n"
                f"Paired r = {safe_pearson(left, right):.2f}"
            ),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=9,
        )
        axis.grid(color="#eeeeee", linewidth=0.7)
        add_panel_label(axis, chr(ord("A") + index))
    figure.suptitle(
        "Team-level division of labor is moderate and varies by team",
        fontsize=16,
        fontweight="bold",
        x=0.06,
        ha="left",
    )
    figure.text(
        0.06,
        0.91,
        (
            "Cramér's V summarizes the association between four players and "
            "role categories (0 = no association; larger = stronger division)."
        ),
        fontsize=10,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    save_figure(figure, output_path)


def plot_persistence_nulls(
    analyses: Sequence[StabilityAnalysis],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))
    for row_index, (analysis, title) in enumerate(
        zip(analyses, ("Six atomic roles", "Three coarse families"))
    ):
        summary = analysis.summary_row
        cosine_axis = axes[row_index, 0]
        agreement_axis = axes[row_index, 1]
        cosine_axis.hist(
            analysis.null_cosines,
            bins=45,
            color="#b7c9d6",
            edgecolor="white",
            linewidth=0.4,
        )
        cosine_axis.axvline(
            float(summary["observedMeanCosine"]),
            color="#d62728",
            linewidth=2.2,
            label="Observed",
        )
        cosine_axis.axvline(
            float(summary["withinTeamPermutationNullCosineMean"]),
            color="#333333",
            linestyle="--",
            linewidth=1.3,
            label="Null mean",
        )
        cosine_axis.set_title(f"{title}: profile cosine", loc="left")
        cosine_axis.set_xlabel("Mean same-player cosine")
        cosine_axis.set_ylabel("Permutation replicates")
        cosine_axis.legend(frameon=False, fontsize=8)

        agreement_axis.hist(
            analysis.null_agreements * 100,
            bins=np.arange(10, 60.5, 1.0),
            color="#d8c4dc",
            edgecolor="white",
            linewidth=0.4,
        )
        agreement_axis.axvline(
            float(summary["observedDominantAgreementPercent"]),
            color="#d62728",
            linewidth=2.2,
            label="Observed",
        )
        agreement_axis.axvline(
            float(
                summary[
                    "withinTeamPermutationNullAgreementMeanPercent"
                ]
            ),
            color="#333333",
            linestyle="--",
            linewidth=1.3,
            label="Null mean",
        )
        agreement_axis.set_title(
            f"{title}: dominant-role agreement", loc="left"
        )
        agreement_axis.set_xlabel("Players with same role (%)")
        agreement_axis.set_ylabel("Permutation replicates")
        agreement_axis.legend(frameon=False, fontsize=8)
        add_panel_label(cosine_axis, chr(ord("A") + row_index * 2))
        add_panel_label(
            agreement_axis, chr(ord("B") + row_index * 2)
        )
    figure.suptitle(
        "Observed role persistence is well above within-team chance",
        fontsize=16,
        fontweight="bold",
        x=0.06,
        ha="left",
    )
    figure.text(
        0.06,
        0.925,
        (
            "Null distributions permute Grid 5 player profiles among the "
            "four teammates in each room."
        ),
        fontsize=10,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    save_figure(figure, output_path)


def csv_value(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.9f}"
    return value


def write_csv(
    path: Path,
    fields: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(fields),
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {field: csv_value(row.get(field, "")) for field in fields}
            )


def markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> str:
    def escape(value: Any) -> str:
        return clean(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(escape(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(escape(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def format_number(value: float, digits: int = 2) -> str:
    text = f"{value:.{digits}f}"
    return text.rstrip("0").rstrip(".")


def format_percent(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}%"


def format_p_value(value: float) -> str:
    if value < 0.0001:
        return "< .0001"
    if value < 0.001:
        return f"= {value:.4f}".replace("0.", ".")
    return f"= {value:.3f}".replace("0.", ".")


def distribution_lookup(
    rows: Sequence[Mapping[str, Any]],
    taxonomy: str,
    measure: str,
    threshold: float | None,
) -> dict[int, tuple[int, float]]:
    selected = [
        row
        for row in rows
        if row["taxonomy"] == taxonomy
        and row["measure"] == measure
        and (
            threshold is None
            or math.isclose(float(row["rcaThreshold"]), threshold)
        )
    ]
    return {
        int(row["roleCount"]): (
            int(row["frequency"]),
            float(row["percent"]),
        )
        for row in selected
    }


def compact_distribution(
    distribution: Mapping[int, tuple[int, float]],
) -> str:
    return "; ".join(
        (
            f"{count}: {frequency} "
            f"({format_percent(percent)})"
        )
        for count, (frequency, percent) in sorted(distribution.items())
        if frequency
    )


def action_workload_share_stability(
    action_rows: Sequence[Mapping[str, Any]],
) -> float:
    selected = [row for row in action_rows if row["action"] == "pickup"]
    profile = {
        (
            clean(row["cohort"]),
            clean(row["roomId"]),
            clean(row["participantId"]),
            clean(row["gridId"]),
        ): float(row["workloadShare"])
        for row in selected
    }
    player_keys = sorted({key[:3] for key in profile})
    return safe_spearman(
        [profile[key + ("4",)] for key in player_keys],
        [profile[key + ("5",)] for key in player_keys],
    )


def report_role_count_table(
    breadth_rows: Sequence[Mapping[str, Any]],
    measure: str,
) -> str:
    distribution = distribution_lookup(
        breadth_rows, "atomic", measure, 1.25
    )
    return markdown_table(
        ["Number of roles", "Count", "Percent"],
        [
            [
                count,
                frequency,
                format_percent(percent),
            ]
            for count, (frequency, percent) in sorted(
                distribution.items()
            )
            if frequency
        ],
    )


def write_report(
    path: Path,
    input_path: Path,
    data: TeamRoleData,
    atomic_rows: Sequence[Mapping[str, Any]],
    family_rows: Sequence[Mapping[str, Any]],
    action_rows: Sequence[Mapping[str, Any]],
    action_summary: Sequence[Mapping[str, Any]],
    persistence_rows: Sequence[Mapping[str, Any]],
    breadth_rows: Sequence[Mapping[str, Any]],
    division_summary: Sequence[Mapping[str, Any]],
    atomic_stability: StabilityAnalysis,
    family_stability: StabilityAnalysis,
) -> None:
    rooms = len({player.room_key for player in data.players})
    action_table = [
        [
            row["actionLabel"],
            f"{int(row['totalEvents']):,}",
            (
                f"{float(row['playerShareMedian']) * 100:.1f}% "
                f"[{float(row['playerShareQ1']) * 100:.1f}, "
                f"{float(row['playerShareQ3']) * 100:.1f}]"
            ),
            (
                f"{float(row['topContributorShareMedian']) * 100:.1f}%"
            ),
            format_number(float(row["effectiveContributorsMedian"]), 2),
            format_number(
                float(row["adjustedShareSpearmanGrid4Grid5"]), 3
            ),
            (
                f"{int(row['sameAdjustedLeaderRooms'])}/"
                f"{int(row['adjustedLeaderEligibleRooms'])}"
            ),
        ]
        for row in action_summary
    ]
    atomic_totals = {
        role: sum(
            int(row[profile_field(role, "count")])
            for row in atomic_rows
        )
        for role in ATOMIC_ROLES
    }
    family_totals = {
        role: sum(
            int(row[profile_field(role, "count")])
            for row in family_rows
        )
        for role in ROLE_FAMILIES
    }
    role_table = [
        [
            ROLE_LABELS[role],
            (
                "Spawner pickup"
                if role == "supply"
                else (
                    "Tabletop pickup or set-down"
                    if role == "handoff"
                    else (
                        "Chopping-board load/start/retrieval"
                        if role == "onion_prep"
                        else (
                            "Stove load/start/retrieval"
                            if role == "soup_cook"
                            else (
                                "Frying-pan load/start/retrieval"
                                if role == "steak_cook"
                                else "Deliver action"
                            )
                        )
                    )
                )
            ),
            f"{atomic_totals[role]:,}",
            format_percent(
                atomic_totals[role] / data.productive_event_count * 100
            ),
        ]
        for role in ATOMIC_ROLES
    ]
    atomic_summary = atomic_stability.summary_row
    family_summary = family_stability.summary_row
    atomic_specific = {
        row["role"]: row for row in atomic_stability.role_rows
    }
    persistence_table = [
        [
            ROLE_LABELS[role],
            format_number(
                float(atomic_specific[role]["pearsonGrid4Grid5"]), 3
            ),
            (
                "["
                + format_number(
                    float(
                        atomic_specific[role][
                            "pearsonRoomBootstrapCiLow"
                        ]
                    ),
                    3,
                )
                + ", "
                + format_number(
                    float(
                        atomic_specific[role][
                            "pearsonRoomBootstrapCiHigh"
                        ]
                    ),
                    3,
                )
                + "]"
            ),
            int(atomic_specific[role]["grid4DominantPlayers"]),
            int(atomic_specific[role]["retainedDominantPlayers"]),
            format_percent(
                float(
                    atomic_specific[role][
                        "retentionPercentOfGrid4Dominant"
                    ]
                )
            ),
        ]
        for role in ATOMIC_ROLES
    ]
    division = {
        (row["taxonomy"], row["scope"]): row
        for row in division_summary
    }
    atomic_v = division[("atomic", "combined")]
    family_v = division[("family", "combined")]
    coverage = distribution_lookup(
        breadth_rows,
        "atomic",
        "behavioral_coverage_per_task",
        None,
    )
    ever = distribution_lookup(
        breadth_rows,
        "atomic",
        "strong_specialization_ever_across_tasks",
        1.25,
    )
    persistent = distribution_lookup(
        breadth_rows,
        "atomic",
        "strong_specialization_persistent_across_tasks",
        1.25,
    )
    sensitivity_rows = []
    for threshold in SENSITIVITY_RCA_THRESHOLDS:
        sensitivity_rows.append(
            [
                format_number(threshold, 2),
                compact_distribution(
                    distribution_lookup(
                        breadth_rows,
                        "atomic",
                        "strong_specialization_per_task",
                        threshold,
                    )
                ),
                compact_distribution(
                    distribution_lookup(
                        breadth_rows,
                        "atomic",
                        "strong_specialization_ever_across_tasks",
                        threshold,
                    )
                ),
                compact_distribution(
                    distribution_lookup(
                        breadth_rows,
                        "atomic",
                        (
                            "strong_specialization_"
                            "persistent_across_tasks"
                        ),
                        threshold,
                    )
                ),
            ]
        )
    first_grid_counts = Counter(
        clean(row["firstGrid"]) for row in persistence_rows
    )
    order_agreement = {
        grid_id: (
            sum(
                bool(row["sameAtomicDominantRole"])
                for row in persistence_rows
                if clean(row["firstGrid"]) == grid_id
            ),
            first_grid_counts[grid_id],
        )
        for grid_id in GRID_IDS
    }
    slot_agreement = {
        slot: (
            sum(
                bool(row["sameAtomicDominantRole"])
                for row in persistence_rows
                if int(row["playerSlot"]) == slot
            ),
            sum(
                1
                for row in persistence_rows
                if int(row["playerSlot"]) == slot
            ),
        )
        for slot in range(1, 5)
    }
    low_activity_rows = sum(
        int(row["productiveActionCount"]) < 10 for row in atomic_rows
    )
    tabletop_set_downs = sum(
        count
        for (
            _,
            payload_variant,
            _,
            _,
        ), count in data.classification_counts.items()
        if payload_variant == "tabletop_set_down_logged_as_pickup"
    )
    same_strong_dominant = sum(
        bool(row["sameStrongAtomicDominantRole"])
        for row in persistence_rows
    )
    same_role_set = sum(
        bool(row["sameNonemptyAtomicRoleSet"])
        for row in persistence_rows
    )
    workload_rho = action_workload_share_stability(action_rows)

    figure_lines = "\n\n".join(
        [
            (
                "![Within-team action shares]"
                f"(figures/{ACTION_SHARE_FIGURE}.png)"
            ),
            (
                "![Atomic role persistence]"
                f"(figures/{ROLE_SCATTER_FIGURE}.png)"
            ),
            (
                "![Dominant-role transitions]"
                f"(figures/{TRANSITION_FIGURE}.png)"
            ),
            (
                "![Role breadth]"
                f"(figures/{BREADTH_FIGURE}.png)"
            ),
            (
                "![Team division of labor]"
                f"(figures/{DIVISION_FIGURE}.png)"
            ),
            (
                "![Observed persistence versus null]"
                f"(figures/{NULL_FIGURE}.png)"
            ),
        ]
    )

    report = f"""# Within-team action roles and cross-task persistence

## Executive answer

The {rooms} retained teams show **clear but incomplete persistence in division
of labor** across the two main layouts. Using six narrowly defined process
roles, the mean same-player profile similarity was
**{float(atomic_summary['observedMeanCosine']):.3f}** (room-bootstrap 95% CI
[{float(atomic_summary['roomBootstrapCosineCiLow']):.3f},
{float(atomic_summary['roomBootstrapCosineCiHigh']):.3f}]), compared with a
within-team permutation null mean of
{float(atomic_summary['withinTeamPermutationNullCosineMean']):.3f}
(`p` {format_p_value(float(atomic_summary['withinTeamPermutationCosineP']))}).

The forced dominant atomic role stayed the same for
**{int(atomic_summary['observedDominantAgreementCount'])}/228 players
({float(atomic_summary['observedDominantAgreementPercent']):.1f}%)**, versus a
within-team null mean of
{float(atomic_summary['withinTeamPermutationNullAgreementMeanPercent']):.1f}%.
When the six stages are collapsed into three broad families, agreement rises
to **{int(family_summary['observedDominantAgreementCount'])}/228
({float(family_summary['observedDominantAgreementPercent']):.1f}%)**. That
difference is substantive: broad labels can hide switches between supply,
handoff, cooking, and delivery stages.

The answer is therefore **persistent but flexible roles**, not universally
fixed roles. {same_strong_dominant} players retained the same dominant atomic
role while meeting the conservative strong-specialization rule in both tasks,
and only {same_role_set} retained exactly the same nonempty set of strong
atomic roles.

## Step 1 — Scope and within-team action distribution

The analysis covers **{len(data.players)} players in {rooms} four-person
teams**, two task layouts per player, and **{data.strict_event_count:,}**
strict-window actions. Grid 4 and Grid 5 are layouts rather than chronological
Task 1/Task 2: {first_grid_counts['4'] // 4} rooms performed Grid 4 first and
{first_grid_counts['5'] // 4} performed Grid 5 first.

{markdown_table(
    [
        "Logged action",
        "Events",
        "Player team-share median [IQR]",
        "Median top-player share",
        "Median effective contributors",
        "Adjusted-share ρ across grids",
        "Same adjusted leader",
    ],
    action_table,
)}

The equal-share benchmark is 25%. Delivery is the most concentrated productive
action: the median team's top deliverer performs about half of deliveries, and
the median effective number of deliverers is well below four. Pickup, drop,
and cooking-start work are more distributed. `cooking_cancel` is sparse and is
treated as a rework diagnostic, not as a productive role.

Total workload share itself is highly persistent across grids
(Spearman ρ = {workload_rho:.3f}). This is why role inference below adjusts for
each player's overall activity rather than calling the busiest player a
specialist in every action.

## Step 2 — Operational role definitions

Every productive event is assigned to exactly one atomic process role:

{markdown_table(
    ["Atomic role", "Event rule", "Events", "Share"],
    role_table,
)}

Raw `pickup` is deliberately not treated as one role. Spawner pickups become
supply, station pickups stay with that station, and tabletop pickups or
set-downs become handoff. This prevents the **{tabletop_set_downs:,} tabletop
set-down events logged as `pickup`** from being misinterpreted as acquisition.

The six roles sum to **{data.productive_event_count:,} events**. The remaining
**{data.cancellation_count:,} `cooking_cancel` events** are all preserved in
the action tables but excluded from role construction. The coarse sensitivity
families are soup production ({family_totals['soup_production']:,} events),
steak production ({family_totals['steak_production']:,}), and service/logistics
({family_totals['service_logistics']:,}).

For player *i*, role *k*, and team-task *t*, the no-specialization expectation
is:

`expected = player total × team role total / team total`.

The main role fingerprint is the adjusted residual from this expectation.
The CSVs also retain raw count, within-team contribution share, revealed
comparative advantage (RCA = observed/expected), and smoothed log2 enrichment.

## Step 3 — Is there division of labor within teams?

The six-role player-by-role tables have median Cramér's V
**{float(atomic_v['median']):.3f}** (IQR
{float(atomic_v['q1']):.3f}–{float(atomic_v['q3']):.3f}) across 114
team-tasks. The three-family version has median
**{float(family_v['median']):.3f}** (IQR
{float(family_v['q1']):.3f}–{float(family_v['q3']):.3f}).
These are descriptive effect sizes, not naïve event-level significance tests,
because kitchen actions are sequential and mechanically related.

The result means roles are neither perfectly equal nor monopolized by one
player. Teams vary substantially, which is visible in Figure 5 and in
`team_task_division_of_labor.csv`.

## Step 4 — Do players keep the same role across tasks?

### Continuous role-profile stability

{markdown_table(
    [
        "Atomic role",
        "Grid 4–5 Pearson r",
        "Room-bootstrap 95% CI",
        "Grid 4 dominant",
        "Retained",
        "Retention",
    ],
    persistence_table,
)}

Continuous specialization correlations are strongest for steak cooking,
delivery, soup cooking, and onion preparation; handoff and supply are more
flexible. The mean six-role cosine similarity is far above the within-team
shuffled null. A separate null that matches Grid 5 players across rooms while
preserving cohort and player slot also has mean
{float(atomic_summary['slotPreservingNullCosineMean']):.3f}
(95% range
[{float(atomic_summary['slotPreservingNullCosineQ025']):.3f},
{float(atomic_summary['slotPreservingNullCosineQ975']):.3f}];
`p` {format_p_value(float(atomic_summary['slotPreservingCosineP']))}).

Dominant atomic-role agreement is similar in both task sequences:
Grid 4 first {order_agreement['4'][0]}/{order_agreement['4'][1]}
({order_agreement['4'][0] / order_agreement['4'][1] * 100:.1f}%) and Grid 5
first {order_agreement['5'][0]}/{order_agreement['5'][1]}
({order_agreement['5'][0] / order_agreement['5'][1] * 100:.1f}%).
By stable player slot, agreement ranges from
{min(value[0] / value[1] for value in slot_agreement.values()) * 100:.1f}% to
{max(value[0] / value[1] for value in slot_agreement.values()) * 100:.1f}%.

### Forced dominant labels

Atomic dominant-role agreement is
{float(atomic_summary['observedDominantAgreementPercent']):.1f}%
(room-bootstrap 95% CI
{float(atomic_summary['roomBootstrapAgreementCiLowPercent']):.1f}–
{float(atomic_summary['roomBootstrapAgreementCiHighPercent']):.1f}%),
with Cohen's κ = {float(atomic_summary['cohenKappa']):.3f}. Coarse-family
agreement is
{float(family_summary['observedDominantAgreementPercent']):.1f}%
(κ = {float(family_summary['cohenKappa']):.3f}). The continuous profile is
the primary result; a dominant label discards legitimate multi-role behavior.

## Step 5 — How many roles does a player have?

There are two different answers.

**Behavioral coverage** counts every stage with at least one action. Per task:
{compact_distribution(coverage)}. In particular,
{coverage[6][0]}/456 player-task rows ({coverage[6][1]:.1f}%) touched all six
stages. Most players therefore do not perform only one kind of work.

**Strong specialization breadth** uses a conservative descriptive rule:
at least {PRIMARY_MINIMUM_COUNT} actions, RCA ≥
{PRIMARY_RCA_THRESHOLD:.2f}, and adjusted residual ≥
{PRIMARY_RESIDUAL_THRESHOLD:.2f}. It is not treated as an event-level
hypothesis test.

Per task:

{report_role_count_table(
    breadth_rows, "strong_specialization_per_task"
)}

Across either task (the union of strong roles):

{report_role_count_table(
    breadth_rows, "strong_specialization_ever_across_tasks"
)}

Roles retained in both tasks (the intersection):

{report_role_count_table(
    breadth_rows, "strong_specialization_persistent_across_tasks"
)}

Thus the typical player participates in five or six stages but shows strong
relative specialization in roughly one or two stages per task. Across both
tasks, the most common distinct-role count is two ({ever[2][0]}/228);
{persistent[0][0]}/228 players have no role that clears the conservative
threshold in both layouts, while
{sum(frequency for count, (frequency, _) in persistent.items() if count > 0)}
/228 retain at least one.

### Threshold sensitivity

{markdown_table(
    [
        "RCA threshold",
        "Per task: roles → n (%)",
        "Ever across tasks: roles → n (%)",
        "Persistent: roles → n (%)",
    ],
    sensitivity_rows,
)}

The exact role count is threshold-dependent, so the report presents the full
sensitivity rather than a single count as ground truth.

## Step 6 — Interpretation for the research questions

1. **Do players have fixed roles?** There is statistically clear, moderate
   player–team/slot role persistence beyond within-team exchangeability. It is
   not complete: {228 - int(atomic_summary['observedDominantAgreementCount'])}
   players change their forced atomic dominant label.
2. **Does the role stay the same across tasks?** Often, but not always.
   Fine-grained dominant roles persist for
   {float(atomic_summary['observedDominantAgreementPercent']):.1f}% of players;
   the broader family persists for
   {float(family_summary['observedDominantAgreementPercent']):.1f}%.
3. **How many roles does a player have?** Most touch five or six stages, while
   the conservative specialization rule identifies one or two strong roles
   for most player-tasks. Across both tasks, players most often show two
   distinct strong atomic roles.

The best characterization is **stable tendencies with flexible gap-filling**,
not rigid one-player/one-role assignments.

## Limitations and claims not supported

- Participant identity, player slot, and team membership are unchanged across
  the two layouts. The analysis can establish a persistent
  **player–team/slot profile**, but cannot separate personal preference from
  local spatial affordances or team coordination, and cannot predict behavior
  in a new team.
- Dominant roles are relative within a team. A "dominant onion-prep" player is
  the most enriched relative to their workload, not necessarily the player
  with the largest raw count.
- Each logged action receives equal weight. The results measure action
  ownership, not time spent, and a station workflow can generate multiple
  actions for one food item.
- The six-role taxonomy is process-based. The three-family sensitivity shows
  how coarsening mechanically raises apparent stability.
- The analysis aggregates each approximately ten-minute task. Temporal halves
  were not used to define roles because midpoint cuts can split cooking chains
  and amplify sparse counts. This report therefore does not claim that a
  player never switches moment-to-moment within a task.
- {low_activity_rows} player-task rows contain fewer than 10 productive
  actions. They are retained and visible; the minimum-count and residual
  criteria limit fragile role assignments.

## Figures

{figure_lines}

PNG and vector PDF versions are provided for every figure.

## Reproducible output files

- Source: `{input_path}`.
- `player_task_role_profiles.csv`: six-role counts and normalized metrics.
- `player_task_role_family_profiles.csv`: three-family sensitivity profiles.
- `player_task_action_shares.csv`: within-team shares for all five actions.
- `player_role_persistence.csv`: paired player results and role-set
  intersections/unions.
- `within_team_action_distribution.csv`: action-share and leader summaries.
- `role_specific_stability.csv`: role correlations, CIs, and retention.
- `role_persistence_summary.csv`: cosine/agreement null tests and bootstrap CIs.
- `dominant_role_transitions.csv`: Grid 4→5 and chronological transitions.
- `role_breadth_distribution.csv`: coverage and threshold sensitivity.
- `team_task_division_of_labor.csv`: team-task Cramér's V.
- `team_division_of_labor_summary.csv`: aggregate and paired-grid summaries.
- `atomic_role_item_counts.csv`: items observed within each atomic role.
- `role_classification_audit.csv`: complete event-to-role accounting.
"""
    path.write_text(report, encoding="utf-8")


def remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def publish_output_directory(
    staged_dir: Path,
    output_dir: Path,
    overwrite: bool,
) -> None:
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. "
            "Re-run with --overwrite to replace it."
        )
    backup_path: Path | None = None
    if output_dir.exists():
        raw_backup = tempfile.mkdtemp(
            prefix=f".{output_dir.name}_backup_",
            dir=output_dir.parent,
        )
        backup_path = Path(raw_backup)
        backup_path.rmdir()
        os.replace(output_dir, backup_path)
    try:
        os.replace(staged_dir, output_dir)
    except BaseException:
        if backup_path is not None and backup_path.exists():
            os.replace(backup_path, output_dir)
        raise
    else:
        if backup_path is not None:
            remove_path(backup_path)


def fields_from_rows(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        raise ValueError("Cannot derive fields from an empty row collection")
    return list(rows[0])


def run_analysis(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    overwrite: bool = False,
    permutations: int = DEFAULT_PERMUTATIONS,
    bootstraps: int = DEFAULT_BOOTSTRAPS,
    seed: int = DEFAULT_SEED,
    specs: Sequence[extraction.CohortSpec] = extraction.COHORT_SPECS,
) -> tuple[Path, int]:
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. "
            "Re-run with --overwrite to replace it."
        )
    if permutations < 100 or bootstraps < 100:
        raise ValueError("At least 100 permutations/bootstraps are required")

    players, windows = load_players_and_windows(specs)
    data = load_role_data(input_path, players, windows)
    atomic_rows = build_player_task_role_rows(data, "atomic")
    family_rows = build_player_task_role_rows(data, "family")
    action_rows = build_player_action_rows(data)
    action_summary = build_action_distribution_summary(action_rows)
    persistence_rows = build_player_persistence_rows(
        data, atomic_rows, family_rows
    )
    breadth_rows = breadth_distribution_rows(atomic_rows, family_rows)
    division_rows = build_team_division_rows(data)
    division_summary = build_team_division_summary(division_rows)
    atomic_stability = analyze_role_stability(
        data,
        atomic_rows,
        "atomic",
        permutations,
        bootstraps,
        seed,
    )
    family_stability = analyze_role_stability(
        data,
        family_rows,
        "family",
        permutations,
        bootstraps,
        seed + 1,
    )
    stability_summary = [
        atomic_stability.summary_row,
        family_stability.summary_row,
    ]
    role_stability_rows = (
        atomic_stability.role_rows + family_stability.role_rows
    )
    transition_rows = (
        atomic_stability.transition_rows
        + family_stability.transition_rows
    )
    role_item_rows = build_role_item_rows(data)
    classification_rows = build_classification_audit_rows(data)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staged_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}_staged_",
            dir=output_dir.parent,
        )
    )
    try:
        figures_dir = staged_dir / FIGURES_DIRNAME
        figures_dir.mkdir()
        write_csv(
            staged_dir / PLAYER_ROLE_FILENAME,
            role_profile_fields(ATOMIC_ROLES),
            atomic_rows,
        )
        write_csv(
            staged_dir / PLAYER_FAMILY_FILENAME,
            role_profile_fields(ROLE_FAMILIES),
            family_rows,
        )
        write_csv(
            staged_dir / PLAYER_ACTION_FILENAME,
            fields_from_rows(action_rows),
            action_rows,
        )
        write_csv(
            staged_dir / PLAYER_PERSISTENCE_FILENAME,
            fields_from_rows(persistence_rows),
            persistence_rows,
        )
        write_csv(
            staged_dir / ACTION_SUMMARY_FILENAME,
            fields_from_rows(action_summary),
            action_summary,
        )
        write_csv(
            staged_dir / ROLE_STABILITY_FILENAME,
            fields_from_rows(role_stability_rows),
            role_stability_rows,
        )
        write_csv(
            staged_dir / STABILITY_SUMMARY_FILENAME,
            fields_from_rows(stability_summary),
            stability_summary,
        )
        write_csv(
            staged_dir / TRANSITION_FILENAME,
            fields_from_rows(transition_rows),
            transition_rows,
        )
        write_csv(
            staged_dir / BREADTH_FILENAME,
            fields_from_rows(breadth_rows),
            breadth_rows,
        )
        write_csv(
            staged_dir / TEAM_DIVISION_FILENAME,
            fields_from_rows(division_rows),
            division_rows,
        )
        write_csv(
            staged_dir / TEAM_DIVISION_SUMMARY_FILENAME,
            fields_from_rows(division_summary),
            division_summary,
        )
        write_csv(
            staged_dir / ROLE_ITEM_FILENAME,
            fields_from_rows(role_item_rows),
            role_item_rows,
        )
        write_csv(
            staged_dir / CLASSIFICATION_AUDIT_FILENAME,
            fields_from_rows(classification_rows),
            classification_rows,
        )

        plot_within_team_action_shares(
            action_rows,
            figures_dir / ACTION_SHARE_FIGURE,
            seed,
        )
        plot_atomic_role_persistence(
            atomic_rows,
            role_stability_rows,
            figures_dir / ROLE_SCATTER_FIGURE,
            seed,
        )
        plot_role_transitions(
            transition_rows,
            figures_dir / TRANSITION_FIGURE,
        )
        plot_role_breadth(
            breadth_rows,
            figures_dir / BREADTH_FIGURE,
        )
        plot_team_division_of_labor(
            division_rows,
            figures_dir / DIVISION_FIGURE,
        )
        plot_persistence_nulls(
            (atomic_stability, family_stability),
            figures_dir / NULL_FIGURE,
        )
        write_report(
            staged_dir / REPORT_FILENAME,
            input_path,
            data,
            atomic_rows,
            family_rows,
            action_rows,
            action_summary,
            persistence_rows,
            breadth_rows,
            division_summary,
            atomic_stability,
            family_stability,
        )
        publish_output_directory(staged_dir, output_dir, overwrite)
    finally:
        if staged_dir.exists():
            remove_path(staged_dir)

    return output_dir, data.strict_event_count


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir, event_count = run_analysis(
        input_path=args.input,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        permutations=args.permutations,
        bootstraps=args.bootstraps,
        seed=args.seed,
    )
    print(
        f"Analyzed {event_count:,} strict main-task events: {output_dir}"
    )
    print(f"Report: {output_dir / REPORT_FILENAME}")
    print(f"Figures: {output_dir / FIGURES_DIRNAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
