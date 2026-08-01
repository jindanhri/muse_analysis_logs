#!/usr/bin/env python3
"""Extract requested postsurvey comments for an audited room cohort.

The default reproduces the canonical 0717 29-room extraction.  A later cohort
can instead be supplied with ``--included-rooms``; in that mode the script
builds the roster directly from ``actual_players_by_room.csv``.  Known survey
nonrespondents can be declared explicitly and are then validated rather than
silently dropped.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "datafiles" / "participant_exports0717final"
DEFAULT_POSTSURVEY = DEFAULT_DATA_DIR / "postsurvey_items.csv"
DEFAULT_ROSTER = DEFAULT_DATA_DIR / "retained_30_room_proficiency_mapping.csv"
DEFAULT_ACTUAL_PLAYERS = DEFAULT_DATA_DIR / "actual_players_by_room.csv"
DEFAULT_OUTPUT = (
    ROOT / "outputs" / "postsurvey_thematic_analysis" / "matched_comments.csv"
)
DEFAULT_EXCLUDED_ROOM = "JM7dHcNmL"
REQUESTED_ITEMS = (
    "nonverbal_strats",
    "effective_comm_strats",
    "coord_challenges",
)
EXPECTED_ROOMS = 29
EXPECTED_PARTICIPANTS = 116


def clean(value: object) -> str:
    return "" if value is None else str(value).strip()


def raw_text(value: object) -> str:
    """Preserve comment text exactly while normalizing a missing cell to empty."""

    return "" if value is None else str(value)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_roster(
    rows: Iterable[dict[str, str]],
    excluded_rooms: set[str],
    *,
    expected_rooms: int = EXPECTED_ROOMS,
    expected_participants: int = EXPECTED_PARTICIPANTS,
) -> dict[str, str]:
    roster: dict[str, str] = {}
    included_rooms: set[str] = set()
    seen_rooms: set[str] = set()

    for row in rows:
        room_id = clean(row.get("roomId"))
        if not room_id:
            raise ValueError("Roster mapping contains a blank roomId")
        if room_id in seen_rooms:
            raise ValueError(f"Roster mapping contains duplicate roomId {room_id!r}")
        seen_rooms.add(room_id)
        if room_id in excluded_rooms:
            continue
        included_rooms.add(room_id)

        for slot in range(1, 5):
            field = f"player{slot}ParticipantId"
            participant_id = clean(row.get(field))
            if not participant_id:
                raise ValueError(f"Room {room_id!r} has a blank {field}")
            prior_room = roster.get(participant_id)
            if prior_room is not None:
                raise ValueError(
                    f"Participant {participant_id!r} is rostered in both "
                    f"{prior_room!r} and {room_id!r}"
                )
            roster[participant_id] = room_id

    unknown_exclusions = excluded_rooms.difference(seen_rooms)
    if unknown_exclusions:
        raise ValueError(
            "Excluded room(s) not present in roster mapping: "
            + ", ".join(sorted(unknown_exclusions))
        )
    if len(included_rooms) != expected_rooms:
        raise ValueError(
            f"Expected {expected_rooms} included rooms; found {len(included_rooms)}"
        )
    if len(roster) != expected_participants:
        raise ValueError(
            f"Expected {expected_participants} unique included participants; "
            f"found {len(roster)}"
        )
    return roster


def load_included_room_ids(rows: Iterable[dict[str, str]]) -> set[str]:
    room_ids: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        room_id = clean(row.get("roomId"))
        if not room_id:
            raise ValueError(f"Included-room list row {row_number} has blank roomId")
        if room_id in room_ids:
            raise ValueError(f"Included-room list repeats roomId {room_id!r}")
        room_ids.add(room_id)
    if not room_ids:
        raise ValueError("Included-room list is empty")
    return room_ids


def build_roster_from_actual_players(
    rows: Iterable[dict[str, str]], included_rooms: set[str]
) -> dict[str, str]:
    roster: dict[str, str] = {}
    found_rooms: set[str] = set()
    for row in rows:
        room_id = clean(row.get("roomId"))
        if room_id not in included_rooms:
            continue
        if room_id in found_rooms:
            raise ValueError(f"Actual-player file contains duplicate roomId {room_id!r}")
        found_rooms.add(room_id)
        player_count = clean(row.get("playerCount"))
        if player_count and player_count != "4":
            raise ValueError(
                f"Included room {room_id!r} has playerCount {player_count!r}"
            )
        for slot in range(1, 5):
            field = f"player{slot}ParticipantId"
            participant_id = clean(row.get(field))
            if not participant_id:
                raise ValueError(f"Room {room_id!r} has a blank {field}")
            prior_room = roster.get(participant_id)
            if prior_room is not None:
                raise ValueError(
                    f"Participant {participant_id!r} is rostered in both "
                    f"{prior_room!r} and {room_id!r}"
                )
            roster[participant_id] = room_id

    missing_rooms = sorted(included_rooms.difference(found_rooms))
    if missing_rooms:
        raise ValueError(
            "Included room(s) missing from actual-player file: "
            + ", ".join(missing_rooms)
        )
    expected_participants = 4 * len(included_rooms)
    if len(roster) != expected_participants:
        raise ValueError(
            f"Expected {expected_participants} unique included participants; "
            f"found {len(roster)}"
        )
    return roster


def extract_comments(
    rows: Iterable[dict[str, str]],
    roster: dict[str, str],
    requested_items: Sequence[str] = REQUESTED_ITEMS,
    allowed_missing_participants: set[str] | None = None,
) -> list[dict[str, str]]:
    requested = set(requested_items)
    extracted: list[dict[str, str]] = []

    for row in rows:
        if clean(row.get("surveyId")).lower() != "postsurvey":
            continue
        item = clean(row.get("item"))
        participant_id = clean(row.get("participantId"))
        if item not in requested or participant_id not in roster:
            continue
        extracted.append(
            {
                "roomId": roster[participant_id],
                "participantId": participant_id,
                "item": item,
                "value": raw_text(row.get("value")),
            }
        )

    keys = Counter((row["participantId"], row["item"]) for row in extracted)
    duplicates = sorted(key for key, count in keys.items() if count != 1)
    if duplicates:
        details = ", ".join(f"{participant}/{item}" for participant, item in duplicates)
        raise ValueError(f"Expected one response per participant/item; found: {details}")

    expected_keys = {
        (participant_id, item)
        for participant_id in roster
        for item in requested_items
    }
    missing = set(expected_keys.difference(keys))
    allowed_missing = allowed_missing_participants or set()
    unknown_allowed = allowed_missing.difference(roster)
    if unknown_allowed:
        raise ValueError(
            "Allowed missing participant(s) are absent from the roster: "
            + ", ".join(sorted(unknown_allowed))
        )
    expected_missing = {
        (participant_id, item)
        for participant_id in allowed_missing
        for item in requested_items
    }
    if missing != expected_missing:
        unexpected = sorted(missing.difference(expected_missing))
        unexpectedly_present = sorted(expected_missing.difference(missing))
        details: list[str] = []
        if unexpected:
            details.append(
                "unexpected missing "
                + ", ".join(
                    f"{participant}/{item}" for participant, item in unexpected
                )
            )
        if unexpectedly_present:
            details.append(
                "declared missing but present "
                + ", ".join(
                    f"{participant}/{item}"
                    for participant, item in unexpectedly_present
                )
            )
        if not details:
            details.append(
                ", ".join(f"{participant}/{item}" for participant, item in sorted(missing))
            )
        raise ValueError("Missing requested response mismatch: " + "; ".join(details))

    respondent_sets = [
        {
            row["participantId"]
            for row in extracted
            if row["item"] == item
        }
        for item in requested_items
    ]
    if any(respondents != respondent_sets[0] for respondents in respondent_sets[1:]):
        details = ", ".join(f"{participant}/{item}" for participant, item in missing)
        raise ValueError(
            "Requested items do not have the same respondent set; missing: "
            + details
        )

    blank = [
        (row["participantId"], row["item"])
        for row in extracted
        if not row["value"].strip()
    ]
    if blank:
        details = ", ".join(f"{participant}/{item}" for participant, item in blank)
        raise ValueError(f"Blank requested response(s): {details}")

    item_order = {item: index for index, item in enumerate(requested_items)}
    extracted.sort(
        key=lambda row: (
            item_order[row["item"]],
            row["roomId"],
            row["participantId"],
        )
    )
    return extracted


def validate_actual_rosters(
    rows: Iterable[dict[str, str]], roster: dict[str, str]
) -> None:
    expected_by_room: dict[str, set[str]] = {}
    for participant_id, room_id in roster.items():
        expected_by_room.setdefault(room_id, set()).add(participant_id)

    actual_by_room: dict[str, set[str]] = {}
    for row in rows:
        room_id = clean(row.get("roomId"))
        if room_id not in expected_by_room:
            continue
        if room_id in actual_by_room:
            raise ValueError(f"Actual-player file contains duplicate roomId {room_id!r}")
        player_count = clean(row.get("playerCount"))
        if player_count and player_count != "4":
            raise ValueError(
                f"Actual-player room {room_id!r} has playerCount {player_count!r}"
            )
        actual_by_room[room_id] = {
            clean(row.get(f"player{slot}ParticipantId")) for slot in range(1, 5)
        }

    missing_rooms = sorted(set(expected_by_room).difference(actual_by_room))
    if missing_rooms:
        raise ValueError(
            "Included mapping room(s) missing from actual-player file: "
            + ", ".join(missing_rooms)
        )
    mismatches = [
        room_id
        for room_id in expected_by_room
        if actual_by_room[room_id] != expected_by_room[room_id]
    ]
    if mismatches:
        raise ValueError(
            "Mapping and actual-player rosters differ for room(s): "
            + ", ".join(sorted(mismatches))
        )


def build_roster_audit_rows(
    rows: Iterable[dict[str, str]],
    roster: dict[str, str],
    allowed_missing_participants: set[str] | None = None,
) -> list[dict[str, str]]:
    """Return an auditable slot/session roster for the included rooms."""

    allowed_missing = allowed_missing_participants or set()
    unknown_allowed = allowed_missing.difference(roster)
    if unknown_allowed:
        raise ValueError(
            "Allowed missing participant(s) are absent from the roster: "
            + ", ".join(sorted(unknown_allowed))
        )

    by_room: dict[str, dict[str, str]] = {}
    included_rooms = set(roster.values())
    for row in rows:
        room_id = clean(row.get("roomId"))
        if room_id not in included_rooms:
            continue
        if room_id in by_room:
            raise ValueError(f"Actual-player file contains duplicate roomId {room_id!r}")
        by_room[room_id] = row

    missing_rooms = sorted(included_rooms.difference(by_room))
    if missing_rooms:
        raise ValueError(
            "Included mapping room(s) missing from actual-player file: "
            + ", ".join(missing_rooms)
        )

    audit_rows: list[dict[str, str]] = []
    for room_id in sorted(included_rooms):
        row = by_room[room_id]
        for slot in range(1, 5):
            participant_id = clean(row.get(f"player{slot}ParticipantId"))
            if roster.get(participant_id) != room_id:
                raise ValueError(
                    f"Actual-player slot mismatch for room {room_id!r}, "
                    f"player {slot}"
                )
            audit_rows.append(
                {
                    "roomId": room_id,
                    "participantId": participant_id,
                    "playerSlot": str(slot),
                    "sessionId": clean(row.get(f"player{slot}SessionId")),
                    "postsurveyAvailable": (
                        "false" if participant_id in allowed_missing else "true"
                    ),
                }
            )
    return audit_rows


def write_csv(path: Path, rows: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["roomId", "participantId", "item", "value"],
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postsurvey", type=Path, default=DEFAULT_POSTSURVEY)
    parser.add_argument("--roster", type=Path, default=DEFAULT_ROSTER)
    parser.add_argument(
        "--actual-players", type=Path, default=DEFAULT_ACTUAL_PLAYERS
    )
    parser.add_argument(
        "--included-rooms",
        type=Path,
        default=None,
        help=(
            "CSV containing the exact included roomId values. When supplied, "
            "the roster is built from --actual-players and --roster is unused."
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--exclude-room",
        action="append",
        default=None,
        help=(
            "Retained room to exclude; repeat for multiple rooms. "
            f"Default: {DEFAULT_EXCLUDED_ROOM}"
        ),
    )
    parser.add_argument(
        "--allow-missing-participant",
        action="append",
        default=None,
        help=(
            "Rostered participant known to have no requested postsurvey rows; "
            "repeat for multiple nonrespondents."
        ),
    )
    parser.add_argument(
        "--roster-output",
        type=Path,
        default=None,
        help=(
            "Optional CSV audit of included participant slots, sessions, and "
            "declared postsurvey availability."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    actual_players = read_csv(args.actual_players)
    if args.included_rooms is not None:
        if args.exclude_room:
            raise ValueError(
                "--exclude-room cannot be combined with --included-rooms"
            )
        included_rooms = load_included_room_ids(read_csv(args.included_rooms))
        roster = build_roster_from_actual_players(
            actual_players, included_rooms
        )
    else:
        excluded_rooms = set(args.exclude_room or [DEFAULT_EXCLUDED_ROOM])
        roster = build_roster(read_csv(args.roster), excluded_rooms)
        validate_actual_rosters(actual_players, roster)
    allowed_missing = set(args.allow_missing_participant or [])
    comments = extract_comments(
        read_csv(args.postsurvey),
        roster,
        allowed_missing_participants=allowed_missing,
    )
    write_csv(args.output, comments)
    if args.roster_output is not None:
        roster_rows = build_roster_audit_rows(
            actual_players,
            roster,
            allowed_missing_participants=allowed_missing,
        )
        args.roster_output.parent.mkdir(parents=True, exist_ok=True)
        with args.roster_output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "roomId",
                    "participantId",
                    "playerSlot",
                    "sessionId",
                    "postsurveyAvailable",
                ],
            )
            writer.writeheader()
            writer.writerows(roster_rows)
    respondent_count = len({row["participantId"] for row in comments})
    print(
        f"Wrote {len(comments)} responses from {respondent_count} respondents "
        f"({len(roster)} assigned participants) in "
        f"{len(set(roster.values()))} rooms to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
