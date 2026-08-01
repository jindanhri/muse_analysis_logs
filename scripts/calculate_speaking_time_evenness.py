"""Calculate fixed-team speaking-time balance from a room-grid summary.

For each four-player room-grid, let ``d_i`` be player ``i``'s speaking
duration and ``p_i = d_i / sum(d)``.  The primary metric is the effective
number of speakers (inverse Simpson concentration):

    N_eff = 1 / sum(p_i**2) = sum(d_i)**2 / sum(d_i**2)

For four players, ``1 <= N_eff <= 4``.  It is the equivalent number of equally
talkative speakers represented by the observed distribution.  Existing
normalized Shannon entropy is retained as a comparison metric.  All four
roster players are included.  An all-zero group has undefined metrics.

Usage:
    python3 scripts/calculate_speaking_time_evenness.py \
        ROOM_GRID_SPEAKING_SUMMARY_CSV OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable

TEAM_SIZE = 4
FLOAT_TOLERANCE = 1e-12
EVENNESS_FILENAME = "room_grid_speaking_evenness.csv"
GRID_SUMMARY_FILENAME = "speaking_evenness_grid_summary.csv"

INPUT_FIELDS = [
    "studyId",
    "roomId",
    "grid",
    "roomName",
    "roomTotalUtteranceCount",
    "roomTotalSpeakingDurationSeconds",
]
for _slot in range(1, TEAM_SIZE + 1):
    INPUT_FIELDS.extend(
        [
            f"player{_slot}ParticipantId",
            f"player{_slot}SessionId",
            f"player{_slot}UtteranceCount",
            f"player{_slot}SpeakingDurationSeconds",
            f"player{_slot}SpeakingRatio",
        ]
    )

EVENNESS_FIELDS = INPUT_FIELDS + [
    "teamSize",
    "activeSpeakerCount",
    "evennessValid",
    "evennessInvalidReason",
    "speakingTimeShannonEntropyNats",
    "maximumSpeakingTimeEntropyNats",
    "speakingTimeEvenness",
    "speakingTimeEffectiveSpeakerCount",
]

GRID_SUMMARY_FIELDS = [
    "grid",
    "groupCount",
    "definedEvennessGroupCount",
    "undefinedEvennessGroupCount",
    "meanSpeakingTimeEvenness",
    "medianSpeakingTimeEvenness",
    "sdSpeakingTimeEvenness",
    "minSpeakingTimeEvenness",
    "maxSpeakingTimeEvenness",
    "meanSpeakingTimeEffectiveSpeakerCount",
    "medianSpeakingTimeEffectiveSpeakerCount",
    "sdSpeakingTimeEffectiveSpeakerCount",
    "minSpeakingTimeEffectiveSpeakerCount",
    "maxSpeakingTimeEffectiveSpeakerCount",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate fixed four-player effective speaker count and "
            "normalized Shannon entropy for every room-grid."
        )
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to room_grid_speaking_summary.csv.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory for room-grid evenness and per-grid summary CSVs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing evenness outputs.",
    )
    parser.add_argument(
        "--shannon-only",
        action="store_true",
        help=(
            "Write the legacy Shannon-only schema. This compatibility mode "
            "omits the appended effective-speaker fields."
        ),
    )
    return parser.parse_args(argv)


def read_summary_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Speaking summary does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        missing = sorted(set(INPUT_FIELDS) - set(reader.fieldnames or []))
        if missing:
            raise ValueError(
                "Speaking summary is missing required column(s): "
                f"{', '.join(missing)}"
            )
        rows = list(reader)
    if not rows:
        raise ValueError("Speaking summary has no data rows.")
    return rows


def parse_nonnegative_int(value: str, field: str, row_number: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{field} must be a non-negative integer in CSV row {row_number}."
        ) from error
    if number < 0:
        raise ValueError(
            f"{field} must be a non-negative integer in CSV row {row_number}."
        )
    return number


def parse_nonnegative_decimal(
    value: str,
    field: str,
    row_number: int,
) -> Decimal:
    try:
        number = Decimal(value)
    except (InvalidOperation, TypeError) as error:
        raise ValueError(
            f"{field} must be a finite non-negative number in CSV row "
            f"{row_number}."
        ) from error
    if not number.is_finite() or number < 0:
        raise ValueError(
            f"{field} must be a finite non-negative number in CSV row "
            f"{row_number}."
        )
    return number


def clamp_unit_interval(value: float) -> float:
    if -FLOAT_TOLERANCE < value < 0:
        return 0.0
    if 1 < value < 1 + FLOAT_TOLERANCE:
        return 1.0
    return value


def speaking_entropy(
    durations: list[Decimal],
) -> tuple[float | None, float | None]:
    if len(durations) != TEAM_SIZE:
        raise ValueError(f"Expected exactly {TEAM_SIZE} speaking durations.")
    if any(not value.is_finite() or value < 0 for value in durations):
        raise ValueError("Speaking durations must be finite and non-negative.")

    total_duration = sum(durations, Decimal(0))
    if total_duration == 0:
        return None, None

    shares = [float(duration / total_duration) for duration in durations]
    entropy = -math.fsum(
        share * math.log(share) for share in shares if share > 0
    )
    if abs(entropy) < FLOAT_TOLERANCE:
        entropy = 0.0
    evenness = clamp_unit_interval(entropy / math.log(TEAM_SIZE))
    if not 0 <= evenness <= 1:
        raise ValueError(f"Calculated evenness is outside [0, 1]: {evenness}")
    return entropy, evenness


def effective_speaker_count(durations: list[Decimal]) -> float | None:
    """Return inverse-Simpson effective speakers for four durations."""

    if len(durations) != TEAM_SIZE:
        raise ValueError(f"Expected exactly {TEAM_SIZE} speaking durations.")
    if any(not value.is_finite() or value < 0 for value in durations):
        raise ValueError("Speaking durations must be finite and non-negative.")

    total_duration = sum(durations, Decimal(0))
    if total_duration == 0:
        return None
    sum_squares = sum(
        (duration * duration for duration in durations), Decimal(0)
    )
    effective_count = float(total_duration * total_duration / sum_squares)
    if 1 - FLOAT_TOLERANCE < effective_count < 1:
        effective_count = 1.0
    if TEAM_SIZE < effective_count < TEAM_SIZE + FLOAT_TOLERANCE:
        effective_count = float(TEAM_SIZE)
    if not 1 <= effective_count <= TEAM_SIZE:
        raise ValueError(
            "Calculated effective speaker count is outside "
            f"[1, {TEAM_SIZE}]: {effective_count}"
        )
    return effective_count


def format_metric(value: float | None) -> str:
    return "" if value is None else f"{value:.12f}"


def analyze_summary_rows(
    rows: Iterable[dict[str, str]],
) -> list[dict[str, str | int]]:
    output_rows: list[dict[str, str | int]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    max_entropy = math.log(TEAM_SIZE)

    for row_number, row in enumerate(rows, start=2):
        key = (row["studyId"], row["roomId"], row["grid"])
        if not all(key) or not row["roomName"]:
            raise ValueError(f"Blank room-grid identity in CSV row {row_number}.")
        if key in seen_keys:
            raise ValueError(f"Duplicate room-grid in CSV row {row_number}: {key}.")
        seen_keys.add(key)

        participant_ids = [
            row[f"player{slot}ParticipantId"]
            for slot in range(1, TEAM_SIZE + 1)
        ]
        session_ids = [
            row[f"player{slot}SessionId"]
            for slot in range(1, TEAM_SIZE + 1)
        ]
        if any(not value for value in participant_ids + session_ids):
            raise ValueError(f"Blank player identity in CSV row {row_number}.")
        if len(set(participant_ids)) != TEAM_SIZE:
            raise ValueError(f"Duplicate participant ID in CSV row {row_number}.")
        if len(set(session_ids)) != TEAM_SIZE:
            raise ValueError(f"Duplicate player session ID in CSV row {row_number}.")

        player_counts = [
            parse_nonnegative_int(
                row[f"player{slot}UtteranceCount"],
                f"player{slot}UtteranceCount",
                row_number,
            )
            for slot in range(1, TEAM_SIZE + 1)
        ]
        player_durations = [
            parse_nonnegative_decimal(
                row[f"player{slot}SpeakingDurationSeconds"],
                f"player{slot}SpeakingDurationSeconds",
                row_number,
            )
            for slot in range(1, TEAM_SIZE + 1)
        ]
        total_count = parse_nonnegative_int(
            row["roomTotalUtteranceCount"],
            "roomTotalUtteranceCount",
            row_number,
        )
        total_duration = parse_nonnegative_decimal(
            row["roomTotalSpeakingDurationSeconds"],
            "roomTotalSpeakingDurationSeconds",
            row_number,
        )

        if total_count != sum(player_counts):
            raise ValueError(f"Player counts do not sum in CSV row {row_number}.")
        if total_duration != sum(player_durations, Decimal(0)):
            raise ValueError(f"Player durations do not sum in CSV row {row_number}.")
        for slot, (count, duration) in enumerate(
            zip(player_counts, player_durations), start=1
        ):
            if (count == 0) != (duration == 0):
                raise ValueError(
                    f"Player {slot} count/duration zero status disagrees in "
                    f"CSV row {row_number}."
                )

        active_speaker_count = sum(duration > 0 for duration in player_durations)
        entropy, evenness = speaking_entropy(player_durations)
        effective_count = effective_speaker_count(player_durations)
        valid = evenness is not None
        if valid != (effective_count is not None):
            raise ValueError(
                f"Speaking metrics disagree on validity in CSV row {row_number}."
            )
        if valid:
            for slot, duration in enumerate(player_durations, start=1):
                expected_ratio = duration / total_duration
                ratio = parse_nonnegative_decimal(
                    row[f"player{slot}SpeakingRatio"],
                    f"player{slot}SpeakingRatio",
                    row_number,
                )
                if abs(ratio - expected_ratio) > Decimal("0.000000000001"):
                    raise ValueError(
                        f"Player {slot} ratio disagrees with duration in CSV "
                        f"row {row_number}."
                    )
        elif any(row[f"player{slot}SpeakingRatio"] for slot in range(1, 5)):
            raise ValueError(
                f"All-zero room-grid ratios must be blank in CSV row {row_number}."
            )

        output_row: dict[str, str | int] = {
            field: row[field] for field in INPUT_FIELDS
        }
        output_row.update(
            {
                "teamSize": TEAM_SIZE,
                "activeSpeakerCount": active_speaker_count,
                "evennessValid": "true" if valid else "false",
                "evennessInvalidReason": (
                    "" if valid else "no_positive_speaking_duration"
                ),
                "speakingTimeShannonEntropyNats": format_metric(entropy),
                "maximumSpeakingTimeEntropyNats": format_metric(max_entropy),
                "speakingTimeEvenness": format_metric(evenness),
                "speakingTimeEffectiveSpeakerCount": format_metric(
                    effective_count
                ),
            }
        )
        output_rows.append(output_row)
    return output_rows


def grid_sort_key(grid: str) -> tuple[int, int | str]:
    return (0, int(grid)) if grid.isdigit() else (1, grid)


def build_grid_summary(
    rows: Iterable[dict[str, str | int]],
) -> list[dict[str, str | int]]:
    rows_by_grid: dict[str, list[dict[str, str | int]]] = {}
    for row in rows:
        rows_by_grid.setdefault(str(row["grid"]), []).append(row)

    summary_rows: list[dict[str, str | int]] = []
    for grid in sorted(rows_by_grid, key=grid_sort_key):
        grid_rows = rows_by_grid[grid]
        values = [
            float(row["speakingTimeEvenness"])
            for row in grid_rows
            if row["speakingTimeEvenness"] != ""
        ]
        effective_counts = [
            float(row["speakingTimeEffectiveSpeakerCount"])
            for row in grid_rows
            if row["speakingTimeEffectiveSpeakerCount"] != ""
        ]
        if len(effective_counts) != len(values):
            raise ValueError(
                f"Grid {grid} has inconsistent speaking-metric validity."
            )
        summary_rows.append(
            {
                "grid": grid,
                "groupCount": len(grid_rows),
                "definedEvennessGroupCount": len(values),
                "undefinedEvennessGroupCount": len(grid_rows) - len(values),
                "meanSpeakingTimeEvenness": format_metric(
                    statistics.fmean(values) if values else None
                ),
                "medianSpeakingTimeEvenness": format_metric(
                    statistics.median(values) if values else None
                ),
                "sdSpeakingTimeEvenness": format_metric(
                    statistics.stdev(values) if len(values) > 1 else None
                ),
                "minSpeakingTimeEvenness": format_metric(
                    min(values) if values else None
                ),
                "maxSpeakingTimeEvenness": format_metric(
                    max(values) if values else None
                ),
                "meanSpeakingTimeEffectiveSpeakerCount": format_metric(
                    statistics.fmean(effective_counts)
                    if effective_counts
                    else None
                ),
                "medianSpeakingTimeEffectiveSpeakerCount": format_metric(
                    statistics.median(effective_counts)
                    if effective_counts
                    else None
                ),
                "sdSpeakingTimeEffectiveSpeakerCount": format_metric(
                    statistics.stdev(effective_counts)
                    if len(effective_counts) > 1
                    else None
                ),
                "minSpeakingTimeEffectiveSpeakerCount": format_metric(
                    min(effective_counts) if effective_counts else None
                ),
                "maxSpeakingTimeEffectiveSpeakerCount": format_metric(
                    max(effective_counts) if effective_counts else None
                ),
            }
        )
    return summary_rows


def ensure_outputs_can_be_written(paths: Iterable[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output already exists: "
            f"{existing[0]}. Re-run with --overwrite to replace it."
        )


def write_csv(
    path: Path,
    rows: Iterable[dict[str, str | int]],
    fields: list[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: row[field] for field in fields} for row in rows
        )


def calculate_file(
    input_path: Path,
    output_dir: Path,
    overwrite: bool = False,
    include_effective_speaker_count: bool = True,
) -> tuple[Path, Path, int, int]:
    input_rows = read_summary_rows(input_path)
    evenness_rows = analyze_summary_rows(input_rows)
    grid_rows = build_grid_summary(evenness_rows)

    evenness_path = output_dir / EVENNESS_FILENAME
    grid_summary_path = output_dir / GRID_SUMMARY_FILENAME
    ensure_outputs_can_be_written(
        [evenness_path, grid_summary_path], overwrite=overwrite
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    evenness_fields = (
        EVENNESS_FIELDS
        if include_effective_speaker_count
        else EVENNESS_FIELDS[:-1]
    )
    grid_summary_fields = (
        GRID_SUMMARY_FIELDS
        if include_effective_speaker_count
        else GRID_SUMMARY_FIELDS[:-5]
    )
    write_csv(evenness_path, evenness_rows, evenness_fields)
    write_csv(grid_summary_path, grid_rows, grid_summary_fields)
    return evenness_path, grid_summary_path, len(evenness_rows), len(grid_rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    evenness_path, grid_path, group_count, grid_count = calculate_file(
        args.input_path,
        args.output_dir,
        overwrite=args.overwrite,
        include_effective_speaker_count=not args.shannon_only,
    )
    print(f"Wrote {group_count} room-grid evenness row(s): {evenness_path}")
    print(f"Wrote {grid_count} grid summary row(s): {grid_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
