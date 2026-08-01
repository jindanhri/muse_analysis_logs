#!/usr/bin/env python3
"""Build the frozen July 23 off-task manual-review set.

This corpus-specific driver reuses the audited grouped-review implementation in
``build_off_task_review.py`` without changing its frozen July 17 selectors.
Selections are exact recording paths and segment indices, protected by the
SHA-256 checksum of the 28-room source transcript.

Usage:
    python scripts/build_off_task_review_0723.py \
      SOURCE_TRANSCRIPT_CSV OUTPUT_DIR [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from build_off_task_review import (
    BuildExpectations,
    GroupDefinition,
    PRIMARY_DECISION_FIELDS,
    SOURCE_FIELDS,
    index_fingerprint,
    run_builder,
)

EXPECTED_SOURCE_SHA256 = (
    "c7763b026d1d1a9f6d1e9917ad5a9b8dc28d85ff242857cf5d80bdd39cda8da5"
)
EXPECTED_SOURCE_ROWS = 3962


class July23ReviewError(ValueError):
    """The frozen July 23 review definition no longer matches its source."""


@dataclass(frozen=True)
class SelectionSpec:
    group_id: str
    category: str
    confidence: str
    room: str
    publisher: str
    rationale: str
    select_all: bool = False
    ranges: tuple[tuple[int, int], ...] = ()
    indices: tuple[int, ...] = ()

    def matches(self, index: int) -> bool:
        if self.select_all:
            return True
        if self.indices:
            return index in self.indices
        return any(start <= index <= end for start, end in self.ranges)


def selection(
    group_id: str,
    category: str,
    confidence: str,
    room: str,
    publisher: str,
    rationale: str,
    *,
    all_rows: bool = False,
    ranges: tuple[tuple[int, int], ...] = (),
    indices: tuple[int, ...] = (),
) -> SelectionSpec:
    return SelectionSpec(
        group_id=group_id,
        category=category,
        confidence=confidence,
        room=room,
        publisher=publisher,
        rationale=rationale,
        select_all=all_rows,
        ranges=ranges,
        indices=indices,
    )


SELECTIONS: tuple[SelectionSpec, ...] = (
    selection(
        "OT23-M01",
        "background_media",
        "strong",
        "T5rgzmUBY",
        "Myty_SCuO",
        "Continuous unrelated immigration lecture, TV news, music, and "
        "prison/HBO interview audio; no gameplay coordination.",
        all_rows=True,
    ),
    selection(
        "OT23-M02",
        "side_conversation",
        "strong",
        "fuphCpn-4",
        "LUzifInkm",
        "Child/parent household conversation about ABCs, a survey, family, "
        "on-screen avatars, and a bathroom rather than teammate speech.",
        all_rows=True,
    ),
    selection(
        "OT23-M03",
        "side_conversation",
        "strong",
        "fuphCpn-4",
        "oockIrSdc",
        "Unrelated household/child conversation, partly Spanish, about an "
        "object, water, and a tree.",
        all_rows=True,
    ),
    selection(
        "OT23-M04",
        "side_conversation",
        "strong",
        "vybjyFa28",
        "vTNp8of_4",
        "Nearby-person interaction followed by sustained family, school, "
        "banking, shopping, PayPal, and survey conversation.",
        ranges=((5, 10), (17, 22), (27, 104)),
    ),
    selection(
        "OT23-M05",
        "side_conversation",
        "strong",
        "vybjyFa28",
        "iiGEkBdhf",
        "Sustained unrelated conversation about Simon, alcohol, a dog, chat, "
        "and ordering; later game reactions are excluded.",
        ranges=((3, 14),),
    ),
    selection(
        "OT23-M06",
        "side_conversation",
        "strong",
        "nO5VL7J7B",
        "O7WT296lx",
        "Family/customer-service phone call; the speaker explicitly realizes "
        "they were not muted before gameplay resumes.",
        ranges=((7, 23),),
    ),
    selection(
        "OT23-M07",
        "side_conversation",
        "strong",
        "Nnox74Yxk",
        "hE6TpgrgI",
        "Nearby-person conversation about ordering and freeze-dried treats; "
        "'I'm gaming' identifies an outside addressee.",
        all_rows=True,
    ),
    selection(
        "OT23-M08",
        "background_media",
        "strong",
        "fSD0GoXhr",
        "99TH51Ssj",
        "Unrelated dialogue followed by clearly transcribed song lyrics.",
        ranges=((8, 15),),
    ),
    selection(
        "OT23-M09",
        "background_media",
        "strong",
        "Kv3UdLPPK",
        "FCuoKFjAu",
        "Smart-door voice notification, mistranscribed as motion/notion.",
        ranges=((1, 2),),
    ),
    selection(
        "OT23-S01",
        "side_conversation",
        "moderate",
        "1ISDT166k",
        "HJWZmMtj4",
        "One track in a same-room discussion about where participants live, "
        "cost of living, weather, and air conditioning.",
        ranges=((50, 60),),
    ),
    selection(
        "OT23-S02",
        "side_conversation",
        "moderate",
        "1ISDT166k",
        "B2rls4S6E",
        "One track in the same-room New York/California/Texas discussion.",
        ranges=((43, 46),),
    ),
    selection(
        "OT23-S03",
        "side_conversation",
        "moderate",
        "1ISDT166k",
        "0Kh3O1Mrc",
        "One track in the same-room location and cost-of-living discussion.",
        ranges=((24, 30),),
    ),
    selection(
        "OT23-S04",
        "side_conversation",
        "moderate",
        "1ISDT166k",
        "mHMxQtxt5",
        "One track in the same-room location/weather discussion.",
        ranges=((52, 53),),
    ),
    selection(
        "OT23-H01",
        "generic_phrase_hallucination",
        "strong",
        "Fme7Gdehk",
        "KCRCEQxDq",
        "Pathological sparse track repeating 'Thank you', 'you', and "
        "'you you' throughout all three tasks with no game content.",
        all_rows=True,
    ),
    selection(
        "OT23-H02",
        "generic_phrase_hallucination",
        "strong",
        "Kv3UdLPPK",
        "VRTTlEak0",
        "Nine exact thank-yous plus the classic decoder phrase 'Thanks for "
        "watching!' on a sparse track.",
        all_rows=True,
    ),
    selection(
        "OT23-H03",
        "generic_phrase_hallucination",
        "strong",
        "Nnox74Yxk",
        "CP3PghqeM",
        "Every retained segment is the identical phrase 'Thank you.'",
        all_rows=True,
    ),
    selection(
        "OT23-H04",
        "decoder_hallucination",
        "strong",
        "vybjyFa28",
        "KyFT2xsu5",
        "Sparse decoder track containing repeated thank-yous and literal "
        "'Silence.' transcriptions.",
        all_rows=True,
    ),
    selection(
        "OT23-H05",
        "generic_phrase_hallucination",
        "moderate",
        "8YH5nCIBX",
        "bNviDks23",
        "Periodic generic thank-you/okay/you fragments without substantive "
        "coordination; initial greeting/game rows are excluded.",
        ranges=((3, 19),),
    ),
    selection(
        "OT23-H06",
        "generic_phrase_hallucination",
        "moderate",
        "ncJWJTLYV",
        "nTDFkcyvi",
        "Sparse track containing only okay, bye, and thank-you phrases.",
        all_rows=True,
    ),
    selection(
        "OT23-H07",
        "generic_phrase_hallucination",
        "strong",
        "ZTvCUFMcv",
        "Imy5YFGGI",
        "Entire sparse track consists of repeated generic decoder phrases.",
        all_rows=True,
    ),
    selection(
        "OT23-H08",
        "generic_phrase_hallucination",
        "strong",
        "fuphCpn-4",
        "XiOcFI0bi",
        "Entire sparse track is okay followed by two identical thank-yous.",
        all_rows=True,
    ),
    selection(
        "OT23-H09",
        "decoder_hallucination",
        "strong",
        "Mkmc_nXsB",
        "Z6vzqDPVf",
        "Entire sparse track is punctuation/generic decoder output.",
        all_rows=True,
    ),
    selection(
        "OT23-H10",
        "generic_phrase_hallucination",
        "moderate",
        "ncJWJTLYV",
        "-bD3toocz",
        "Repeated hello/thank-you/punctuation blocks on a track that also has "
        "real game reactions; only the suspicious blocks are selected.",
        ranges=(
            (3, 5),
            (11, 19),
            (21, 27),
            (29, 29),
            (36, 36),
            (45, 51),
            (55, 55),
            (59, 59),
        ),
    ),
    selection(
        "OT23-H11",
        "generic_phrase_hallucination",
        "moderate",
        "a47pxebMr",
        "gkFqKIT41",
        "Seven identical thank-yous within about eleven seconds; could be one "
        "real acknowledgement split/repeated by alignment.",
        ranges=((34, 40),),
    ),
    selection(
        "OT23-H12",
        "generic_phrase_hallucination",
        "moderate",
        "aH04eFVUH",
        "zwRPbjDY1",
        "Repeated exact thank-yous on a sparse mixed track; audio is needed.",
        indices=(6, 7, 8, 9, 11, 12, 13, 14),
    ),
    selection(
        "OT23-H13",
        "generic_phrase_hallucination",
        "moderate",
        "UlrRepXO_",
        "Khyk10f9p",
        "Repeated exact thank-yous on a mixed track; audio is needed.",
        indices=(2, 3, 8, 9, 14, 16),
    ),
    selection(
        "OT23-H14",
        "generic_phrase_hallucination",
        "moderate",
        "Mkmc_nXsB",
        "HS0XGyykb",
        "Repeated exact thank-yous on a mixed sparse track.",
        indices=(2, 6, 7, 8, 10),
    ),
    selection(
        "OT23-H15",
        "generic_phrase_hallucination",
        "moderate",
        "UlrRepXO_",
        "y2G_HFX6H",
        "Two-row all-thank-you track; insufficient text evidence without audio.",
        all_rows=True,
    ),
    selection(
        "OT23-H16",
        "generic_phrase_hallucination",
        "moderate",
        "Kv3UdLPPK",
        "HAM3aFX8q",
        "Two-row all-thank-you track; insufficient text evidence without audio.",
        all_rows=True,
    ),
    selection(
        "OT23-H17",
        "generic_phrase_hallucination",
        "moderate",
        "ai3PRceQw",
        "Z8zt9Mrus",
        "Two-row all-thank-you track; insufficient text evidence without audio.",
        all_rows=True,
    ),
    selection(
        "OT23-H18",
        "generic_phrase_hallucination",
        "moderate",
        "OKJA_efXH",
        "e2zENwSJi",
        "Two-row all-thank-you track; insufficient text evidence without audio.",
        all_rows=True,
    ),
    selection(
        "OT23-H19",
        "generic_phrase_hallucination",
        "moderate",
        "Nnox74Yxk",
        "-Zpp2Tj1c",
        "Two-row all-thank-you track; insufficient text evidence without audio.",
        all_rows=True,
    ),
    selection(
        "OT23-H20",
        "decoder_hallucination",
        "moderate",
        "Mkmc_nXsB",
        "NCE_HMGQ0",
        "Two-row punctuation/thank-you sparse track.",
        all_rows=True,
    ),
    selection(
        "OT23-H21",
        "decoder_hallucination",
        "strong",
        "fSD0GoXhr",
        "fsLyl0Vwu",
        "Periodic thank-yous mixed with abstract, nonsensical fragments and no "
        "game coordination.",
        all_rows=True,
    ),
    selection(
        "OT23-H22",
        "decoder_hallucination",
        "strong",
        "fSD0GoXhr",
        "99TH51Ssj",
        "Five punctuation-only fragments sharing one low-confidence decoder "
        "block.",
        ranges=((3, 7),),
    ),
    selection(
        "OT23-H23",
        "generic_phrase_hallucination",
        "moderate",
        "fSD0GoXhr",
        "99TH51Ssj",
        "Two thank-yous and an isolated 'Oh' before the confirmed media block.",
        ranges=((0, 2),),
    ),
    selection(
        "OT23-H24",
        "generic_phrase_hallucination",
        "moderate",
        "fSD0GoXhr",
        "-c75R8a55",
        "Two-row sparse track containing thank-you and sorry.",
        all_rows=True,
    ),
    selection(
        "OT23-H25",
        "generic_phrase_hallucination",
        "moderate",
        "fSD0GoXhr",
        "1jvR4bQJd",
        "Single isolated thank-you in a room dominated by media/generic audio.",
        all_rows=True,
    ),
    selection(
        "OT23-A01",
        "side_conversation",
        "moderate",
        "Fme7Gdehk",
        "PF8kKQAHF",
        "Sparse track includes an unrelated workplace statement plus generic "
        "fragments; review the complete track together.",
        all_rows=True,
    ),
    selection(
        "OT23-A02",
        "generic_phrase_hallucination",
        "moderate",
        "Fme7Gdehk",
        "nxX_URsSc",
        "Three-row okay/come-on/bye track in a room dominated by generic audio.",
        all_rows=True,
    ),
    selection(
        "OT23-A03",
        "generic_phrase_hallucination",
        "moderate",
        "Fme7Gdehk",
        "oN1h0hIil",
        "Single isolated thank-you in a room dominated by generic audio.",
        all_rows=True,
    ),
    selection(
        "OT23-A04",
        "generic_phrase_hallucination",
        "moderate",
        "Kv3UdLPPK",
        "FCuoKFjAu",
        "Remaining generic rows from the smart-door track, kept separate from "
        "the confirmed notification block.",
        indices=(0, 3, 4),
    ),
    selection(
        "OT23-A05",
        "generic_phrase_hallucination",
        "moderate",
        "Kv3UdLPPK",
        "1JTQ7PQhj",
        "Two-row hello/you track with no task coordination.",
        all_rows=True,
    ),
    selection(
        "OT23-A06",
        "generic_phrase_hallucination",
        "moderate",
        "fuphCpn-4",
        "LIg-w2w5k",
        "Single thank-you track in a room dominated by household conversation.",
        all_rows=True,
    ),
    selection(
        "OT23-A07",
        "generic_phrase_hallucination",
        "moderate",
        "9mIaknYSH",
        "0_WNsLsjN",
        "Two-row thank-you/so track with no task coordination.",
        all_rows=True,
    ),
    selection(
        "OT23-A08",
        "generic_phrase_hallucination",
        "moderate",
        "9mIaknYSH",
        "y9yegTK7V",
        "Single isolated thank-you; audio confirmation is required.",
        all_rows=True,
    ),
    selection(
        "OT23-A09",
        "generic_phrase_hallucination",
        "moderate",
        "8YH5nCIBX",
        "f8SMikk7M",
        "Two generic fragments on an otherwise sparse track.",
        all_rows=True,
    ),
    selection(
        "OT23-A10",
        "generic_phrase_hallucination",
        "moderate",
        "OKJA_efXH",
        "Nrtb3k1Xm",
        "Single sparse generic row; review only.",
        all_rows=True,
    ),
    selection(
        "OT23-A11",
        "generic_phrase_hallucination",
        "moderate",
        "C5BHnF4k-",
        "XT3RwVsAE",
        "Three-row sparse track with thank-you and repeated generic reaction.",
        all_rows=True,
    ),
    selection(
        "OT23-A12",
        "generic_phrase_hallucination",
        "moderate",
        "T5rgzmUBY",
        "qo9bC7jpx",
        "Three-row no/thank-you/morning track alongside confirmed background "
        "media in the room.",
        all_rows=True,
    ),
    selection(
        "OT23-A13",
        "side_conversation",
        "moderate",
        "EUY4LdDbh",
        "VQgEnsg5X",
        "Isolated 'I love you' amid game startup; likely addressed to someone "
        "nearby, but audio/context confirmation is required.",
        indices=(9,),
    ),
    selection(
        "OT23-A14",
        "side_conversation",
        "moderate",
        "nO5VL7J7B",
        "xQYamZ9M3",
        "Sparse unrelated/nonsensical fragments plus a later 'Love you'; "
        "review separately from the confirmed phone-call track.",
        indices=(11, 12, 13, 14, 15, 25),
    ),
    selection(
        "OT23-A15",
        "side_conversation",
        "moderate",
        "a47pxebMr",
        "Obzx2mHp6",
        "Ambiguous pre-game-speech phrase about assessing weight; audio is "
        "needed before treating it as off-task.",
        indices=(3, 4),
    ),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the frozen July 23 grouped off-task review set."
    )
    parser.add_argument("source_transcript_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace the three review CSVs if they exist.",
    )
    return parser.parse_args(argv)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_tracks(
    path: Path,
) -> dict[tuple[str, str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Source transcript does not exist: {path}")
    actual_sha256 = file_sha256(path)
    if actual_sha256 != EXPECTED_SOURCE_SHA256:
        raise July23ReviewError(
            "Source transcript SHA-256 mismatch: expected "
            f"{EXPECTED_SOURCE_SHA256}, found {actual_sha256}."
        )

    with path.open("r", encoding="utf-8-sig", newline="") as source_file:
        reader = csv.DictReader(source_file)
        if tuple(reader.fieldnames or ()) != tuple(SOURCE_FIELDS):
            raise July23ReviewError("Source transcript schema mismatch.")
        rows = list(reader)
    if len(rows) != EXPECTED_SOURCE_ROWS:
        raise July23ReviewError(
            f"Source transcript row count mismatch: expected "
            f"{EXPECTED_SOURCE_ROWS}, found {len(rows)}."
        )

    tracks: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        tracks[(row["study_room_id"], row["publisher_identity"])].append(row)
    return tracks


def snapshot_rows(
    selected: Sequence[dict[str, str]],
) -> tuple[tuple[int, str], ...]:
    positions = sorted({0, len(selected) // 2, len(selected) - 1})
    return tuple(
        (int(selected[position]["segment_index"]), selected[position]["text"])
        for position in positions
    )


def build_definitions(
    tracks: dict[tuple[str, str], list[dict[str, str]]],
) -> tuple[tuple[GroupDefinition, ...], BuildExpectations]:
    definitions: list[GroupDefinition] = []
    claimed: dict[tuple[str, int], str] = {}

    for spec in SELECTIONS:
        track = tracks.get((spec.room, spec.publisher), [])
        if not track:
            raise July23ReviewError(
                f"{spec.group_id}: missing room/publisher track "
                f"{spec.room}/{spec.publisher}."
            )
        paths = {row["transcript_relative_path"] for row in track}
        if len(paths) != 1:
            raise July23ReviewError(
                f"{spec.group_id}: room/publisher maps to {len(paths)} paths."
            )
        selected = [
            row for row in track if spec.matches(int(row["segment_index"]))
        ]
        if not selected:
            raise July23ReviewError(f"{spec.group_id}: selector matched no rows.")
        for row in selected:
            key = (row["transcript_relative_path"], int(row["segment_index"]))
            previous = claimed.get(key)
            if previous is not None:
                raise July23ReviewError(
                    f"{spec.group_id}: overlaps {previous} at {key[0]}#{key[1]}."
                )
            claimed[key] = spec.group_id

        recommendation = "remove" if spec.confidence == "strong" else "review"
        definitions.append(
            GroupDefinition(
                group_id=spec.group_id,
                category=spec.category,
                confidence=spec.confidence,
                recommendation=recommendation,
                study_room_id=spec.room,
                publisher_identity=spec.publisher,
                transcript_relative_path=next(iter(paths)),
                expected_path_row_count=len(track),
                expected_selected_count=len(selected),
                expected_primary_removed_count=0,
                expected_index_sha256=index_fingerprint(
                    int(row["segment_index"]) for row in selected
                ),
                rationale=spec.rationale,
                snapshots=snapshot_rows(selected),
                select_all=spec.select_all,
                index_ranges=spec.ranges,
                exact_indices=spec.indices,
            )
        )

    group_counts = Counter(definition.category for definition in definitions)
    segment_counts: Counter[str] = Counter()
    for definition in definitions:
        segment_counts[definition.category] += definition.expected_selected_count
    expectations = BuildExpectations(
        group_count=len(definitions),
        segment_count=sum(
            definition.expected_selected_count for definition in definitions
        ),
        category_group_counts=tuple(sorted(group_counts.items())),
        category_segment_counts=tuple(sorted(segment_counts.items())),
    )
    return tuple(definitions), expectations


def write_empty_primary_decisions(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(PRIMARY_DECISION_FIELDS)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    tracks = source_tracks(args.source_transcript_csv)
    definitions, expectations = build_definitions(tracks)

    with tempfile.TemporaryDirectory(prefix="off-task-0723-") as temporary:
        primary_decisions = Path(temporary) / "no_primary_removals.csv"
        write_empty_primary_decisions(primary_decisions)
        summary = run_builder(
            args.source_transcript_csv,
            primary_decisions,
            args.output_dir,
            overwrite=args.overwrite,
            groups=definitions,
            expectations=expectations,
        )

    category_text = ", ".join(
        f"{category}={count}"
        for category, count in sorted(summary.category_segment_counts.items())
    )
    print(
        "July 23 off-task review summary: "
        f"groups={summary.group_count}, segments={summary.segment_count}, "
        f"{category_text}"
    )
    for path in summary.output_paths:
        print(f"Wrote: {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        July23ReviewError,
        FileExistsError,
        OSError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}")
        raise SystemExit(2) from error
