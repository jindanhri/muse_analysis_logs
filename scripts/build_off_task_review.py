#!/usr/bin/env python3
"""Build a reproducible manual-review set for off-task transcript segments.

The selector manifest in this module records the conservative corpus review of
the 30-room task-period transcript. It intentionally does not make new review
decisions. Rows already marked 'remove' in the primary quality-review file are
excluded; 'keep' and 'defer' rows remain eligible.

Usage:

    python scripts/build_off_task_review.py \
      SOURCE_TRANSCRIPT_CSV PRIMARY_DECISIONS_CSV OUTPUT_DIR [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Sequence


GROUPS_FILENAME = "off_task_review_groups.csv"
SEGMENTS_FILENAME = "off_task_review_segments.csv"
DECISIONS_FILENAME = "off_task_review_group_decisions.csv"

SOURCE_FIELDS = [
    "study_id",
    "study_room_id",
    "livekit_room_sid",
    "room_name",
    "recording_session_id",
    "participant_id",
    "participant_session_id",
    "publisher_identity",
    "preset_id",
    "egress_id",
    "media_relative_path",
    "transcript_relative_path",
    "segment_index",
    "text",
    "recording_start_sec",
    "recording_end_sec",
    "absolute_start_ns",
    "absolute_end_ns",
    "absolute_start_ms",
    "absolute_end_ms",
    "absolute_start_utc",
    "absolute_end_utc",
    "avg_logprob",
    "language",
    "model",
    "whisperx_version",
    "aligned",
    "task_grid",
    "task_asset",
    "task_period_index",
    "task_start_ns",
    "task_end_ns",
    "task_start_ms",
    "task_end_ms",
    "task_start_utc",
    "task_end_utc",
    "task_overlap_ns",
    "task_overlap_sec",
    "crosses_task_boundary",
]

PRIMARY_DECISION_FIELDS = [
    "review_id",
    "transcript_relative_path",
    "segment_index",
    "decision",
    "decision_reason",
    "decided_by",
    "decided_at_utc",
]

GROUP_FIELDS = [
    "group_id",
    "category",
    "confidence",
    "recommendation",
    "study_ids",
    "study_room_id",
    "participant_ids",
    "participant_session_ids",
    "publisher_identity",
    "media_relative_paths",
    "transcript_relative_path",
    "selector_expression",
    "expected_path_row_count",
    "selector_matched_row_count",
    "primary_removed_count",
    "selected_segment_count",
    "selected_index_sha256",
    "selected_segment_index_ranges",
    "source_csv_line_ranges",
    "recording_start_sec_min",
    "recording_end_sec_max",
    "absolute_start_ns_min",
    "absolute_end_ns_max",
    "absolute_start_utc_min",
    "absolute_end_utc_max",
    "task_grids",
    "task_assets",
    "rationale",
    "representative_texts",
]

DECISION_OUTPUT_FIELDS = [
    "group_id",
    "decision",
    "decision_reason",
    "decided_by",
    "decided_at_utc",
]

ALLOWED_DECISIONS = {"remove", "keep", "defer"}
ALLOWED_CATEGORIES = {
    "background_media",
    "decoder_hallucination",
    "side_conversation",
    "generic_phrase_hallucination",
}
ALLOWED_CONFIDENCE = {"strong", "moderate"}
ALLOWED_RECOMMENDATIONS = {"remove", "review"}
NONNEGATIVE_INTEGER = re.compile(r"(?:0|[1-9][0-9]*)\Z")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


class ReviewBuildError(ValueError):
    """An input or manifest inconsistency that prevents a trusted export."""


@dataclass(frozen=True)
class GroupDefinition:
    group_id: str
    category: str
    confidence: str
    recommendation: str
    study_room_id: str
    publisher_identity: str
    transcript_relative_path: str
    expected_path_row_count: int
    expected_selected_count: int
    expected_primary_removed_count: int
    expected_index_sha256: str
    rationale: str
    snapshots: tuple[tuple[int, str], ...]
    select_all: bool = False
    index_ranges: tuple[tuple[int, int], ...] = ()
    exact_indices: tuple[int, ...] = ()
    required_text: str = ""

    def matches(self, segment_index: int) -> bool:
        if self.select_all:
            return True
        if self.exact_indices:
            return segment_index in self.exact_indices
        return any(
            start <= segment_index <= end
            for start, end in self.index_ranges
        )

    @property
    def selector_expression(self) -> str:
        if self.select_all:
            return "ALL"
        if self.exact_indices:
            return ",".join(str(index) for index in self.exact_indices)
        return ";".join(
            str(start) if start == end else f"{start}-{end}"
            for start, end in self.index_ranges
        )


@dataclass(frozen=True)
class BuildExpectations:
    group_count: int
    segment_count: int
    category_group_counts: tuple[tuple[str, int], ...]
    category_segment_counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class SourceRecord:
    source_csv_line: int
    values: dict[str, str]
    segment_index: int

    @property
    def transcript_relative_path(self) -> str:
        return self.values["transcript_relative_path"]

    @property
    def key(self) -> tuple[str, int]:
        return (self.transcript_relative_path, self.segment_index)


@dataclass(frozen=True)
class BuildSummary:
    group_count: int
    segment_count: int
    category_group_counts: dict[str, int]
    category_segment_counts: dict[str, int]
    primary_remove_count: int
    output_paths: tuple[Path, Path, Path]


def group(
    group_id: str,
    category: str,
    confidence: str,
    recommendation: str,
    room: str,
    publisher: str,
    path: str,
    path_count: int,
    selected_count: int,
    removed_count: int,
    fingerprint: str,
    rationale: str,
    snapshots: tuple[tuple[int, str], ...],
    *,
    select_all: bool = False,
    ranges: tuple[tuple[int, int], ...] = (),
    indices: tuple[int, ...] = (),
    required_text: str = "",
) -> GroupDefinition:
    """Keep the large declarative manifest compact and readable."""

    return GroupDefinition(
        group_id=group_id,
        category=category,
        confidence=confidence,
        recommendation=recommendation,
        study_room_id=room,
        publisher_identity=publisher,
        transcript_relative_path=path,
        expected_path_row_count=path_count,
        expected_selected_count=selected_count,
        expected_primary_removed_count=removed_count,
        expected_index_sha256=fingerprint,
        rationale=rationale,
        snapshots=snapshots,
        select_all=select_all,
        index_ranges=ranges,
        exact_indices=indices,
        required_text=required_text,
    )


def generic_thanks_group(
    group_id: str,
    room: str,
    publisher: str,
    path: str,
    path_count: int,
    indices: tuple[int, ...],
    fingerprint: str,
) -> GroupDefinition:
    return group(
        group_id,
        "generic_phrase_hallucination",
        "moderate",
        "review",
        room,
        publisher,
        path,
        path_count,
        len(indices),
        0,
        fingerprint,
        "Exact 'Thank you.' appears repeatedly on a sparse publisher track at widely separated times; audio confirmation is required.",
        ((indices[0], "Thank you."),),
        indices=indices,
        required_text="Thank you.",
    )


DEFAULT_GROUPS: tuple[GroupDefinition, ...] = (
    group(
        "OT-A",
        "background_media",
        "strong",
        "remove",
        "FJo7npG26",
        "vb4B-qdXV",
        "session_20260717-182046_FJo7npG26/vb4B-qdXV/vb4B-qdXV.mp4.whisperx.json",
        509,
        508,
        1,
        "2df5f5c26ceb1dcec997dbb8032b08bf6af46b6c5b2c554419fc493af74d302d",
        "Stand-up-comedy audio about an audience, stage, relationships, and jiu-jitsu; no gameplay dialogue.",
        (
            (18, "You and everything in here suck every day."),
            (562, "Hello, Derek."),
        ),
        select_all=True,
    ),
    group(
        "OT-I",
        "decoder_hallucination",
        "strong",
        "remove",
        "BHChOhKLd",
        "5EVmdq-Io",
        "session_20260717-183625_BHChOhKLd/5EVmdq-Io/5EVmdq-Io.mp4.whisperx.json",
        85,
        12,
        0,
        "23e0a1cde8dd033087f44e952bbfc28893d4835df10d8b70d96c450d2227e19b",
        "Three isolated decoder blocks repeat identical non-task sentences.",
        (
            (4, "So, I've been wanting to do this for a long time."),
            (52, "And I think that's really important."),
        ),
        ranges=((4, 7), (29, 31), (52, 56)),
    ),
    group(
        "OT-F",
        "background_media",
        "strong",
        "remove",
        "loWORb3JY",
        "wZbk7sk27",
        "session_20260717-211358_loWORb3JY/wZbk7sk27/wZbk7sk27.mp4.whisperx.json",
        100,
        93,
        2,
        "d3ebd247bf0491fd5166d571d1fced31b532a946f6c6b37407599c9f53e454bd",
        "Continuous pop-song lyrics rather than task communication.",
        (
            (42, "Oh, baby, there ain't no mountain high enough."),
            (
                92,
                "So baby, let's get kinky, get freaky, let's make this thing get crazy.",
            ),
        ),
        ranges=((5, 108),),
    ),
    group(
        "OT-E",
        "background_media",
        "strong",
        "remove",
        "MV_b7wDse",
        "8nvrR8dpq",
        "session_20260717-194255_MV_b7wDse/8nvrR8dpq/8nvrR8dpq.mp4.whisperx.json",
        267,
        255,
        2,
        "d7da8e786476b3be770dcc212cd3732bc460393d305d8a36376cad6f8c14c031",
        "King of the Hill audio about Nine Rivers and Alamo beer; a same-room task speaker identifies the show by name.",
        (
            (21, "Nine Rivers isn't about whether you're Asian or not."),
            (264, "What am I, some kind of baby?"),
        ),
        ranges=((8, 34), (42, 193), (196, 230), (232, 284)),
    ),
    group(
        "OT-B",
        "background_media",
        "strong",
        "remove",
        "Rh5h4ERlv",
        "dv7D5Ng3N",
        "session_20260717-193550_Rh5h4ERlv/dv7D5Ng3N/dv7D5Ng3N.mp4.whisperx.json",
        100,
        85,
        15,
        "c2b011e8a6e6c8c48c7d69461a24436a55cdede05c8f30d1493c40e6cf595655",
        "Cartoon and viral-video dialogue; a study speaker mentions a different game/audio in the background.",
        (
            (1, "Let's have a little respect for public transportation."),
            (97, "Sonic meet Knuckles."),
        ),
        select_all=True,
    ),
    group(
        "OT-C",
        "background_media",
        "strong",
        "remove",
        "mADtR7bv6",
        "CaeORp0Nw",
        "session_20260717-192932_mADtR7bv6/CaeORp0Nw/CaeORp0Nw.mp4.whisperx.json",
        200,
        191,
        9,
        "86c21d448290a711cd8d936dcd7227f19925928b0fd6fa089fbb39fa2e700a2c",
        "Legal/interview-style media about a death, court, books, and speakers rather than the cooking task.",
        (
            (27, "I mean, do you doubt what you did caused her death?"),
            (
                168,
                "I mean, if she found out she had a concussion or something, I just couldn't bear that.",
            ),
        ),
        select_all=True,
    ),
    group(
        "OT-D",
        "background_media",
        "strong",
        "remove",
        "jn5u_cZqG",
        "CmoqMp-mA",
        "session_20260717-193240_jn5u_cZqG/CmoqMp-mA/CmoqMp-mA.mp4.whisperx.json",
        236,
        236,
        0,
        "94c81ce53c95e7745d47ac8e67cc935be7562fe78a4a24f1084eb9e9679849dd",
        "Children's Marvel cartoon and another child's game, including Groot, Rocket, Lizard, slime, and spider dialogue.",
        (
            (57, "Oh, Miles."),
            (
                211,
                "Sometimes when I drink too fast, I get the hiccups, and when I get the hiccups, I kind of lose control over my stretching powers.",
            ),
        ),
        select_all=True,
    ),
    group(
        "OT-G",
        "background_media",
        "strong",
        "remove",
        "jzQTUjbT6",
        "nB53eOhSN",
        "session_20260717-202346_jzQTUjbT6/nB53eOhSN/nB53eOhSN.mp4.whisperx.json",
        158,
        56,
        2,
        "2b82311b380338ce6ed6dd417efa95880b41feb9701f30fdc84afd40c93e143e",
        "Children's inside/outside-voice and peek-a-boo videos interleaved with genuine gameplay.",
        (
            (1, "One, two, three, four, five, six, seven, eight."),
            (
                77,
                "Hey, does everyone want to play the hide and peek-a-boo game?",
            ),
        ),
        ranges=((1, 24), (38, 53), (68, 72), (76, 82), (96, 101)),
    ),
    group(
        "OT-H",
        "background_media",
        "strong",
        "remove",
        "tjN6eNtks",
        "GKmwIFnzU",
        "session_20260717-194536_tjN6eNtks/GKmwIFnzU/GKmwIFnzU.mp4.whisperx.json",
        10,
        10,
        0,
        "ad1caf14c203cb8310aa37ee9a5272b38eb874ae62687c6678189af53631dee9",
        "Fragmentary lecture/drama dialogue about concerns, a son, and a trap, with no cooking-task context.",
        (
            (
                16,
                "I'm gonna talk about my son, Brian, who knows, because I think my son Brian knows.",
            ),
            (
                23,
                "Well, then, on the off chance this is actually genuine, I just want you to know that I'm incredibly touched",
            ),
        ),
        select_all=True,
    ),
    group(
        "OT-J",
        "decoder_hallucination",
        "strong",
        "remove",
        "TeDJgLdXM",
        "jcn5gC22t",
        "session_20260717-192435_TeDJgLdXM/jcn5gC22t/jcn5gC22t.mp4.whisperx.json",
        38,
        10,
        0,
        "df5098e9025c65cdd785723c24c138a85d4f08e1c4e65158451d03a6e0226282",
        "Isolated generic thanks include the classic Whisper phrase 'Thank you for watching' followed by 'Bye'.",
        ((18, "Thank you for watching."), (19, "Bye.")),
        ranges=((17, 23), (33, 33), (37, 38)),
    ),
    group(
        "OT-K",
        "side_conversation",
        "moderate",
        "review",
        "3QkrtpWXj",
        "QcNwox6B6",
        "session_20260717-203122_3QkrtpWXj/QcNwox6B6/QcNwox6B6.mp4.whisperx.json",
        255,
        218,
        0,
        "d32ead1a7aa120bf101d49c38eba389b368e545bf00563b314b25d96ccc391d9",
        "Long real side conversations cover breakfast, workplace facilities, golf, clothing, coworkers, cars, and computers.",
        (
            (29, "It's always pretty warm in here, I've noticed."),
            (253, "Guy is the president of the computer club."),
        ),
        ranges=(
            (2, 10),
            (29, 113),
            (132, 148),
            (155, 211),
            (215, 264),
        ),
    ),
    group(
        "OT-L",
        "side_conversation",
        "moderate",
        "review",
        "GRnOcCOTe",
        "6ohWZ7KDm",
        "session_20260717-185950_GRnOcCOTe/6ohWZ7KDm/6ohWZ7KDm.mp4.whisperx.json",
        20,
        11,
        0,
        "b01baabe6e0e5ed84910189f6301320da325eef65af687d99f7dfec0f6c18a7d",
        "A personal TANF caseworker call, including identifying details and housing timing.",
        (
            (
                12,
                "I need a case manager, a case worker to look at my TANF case because it's for one time.",
            ),
            (
                17,
                "but I can't wait another two months because I waited two months just to live with him.",
            ),
        ),
        ranges=((7, 17),),
    ),
    group(
        "OT-M",
        "side_conversation",
        "moderate",
        "review",
        "GRnOcCOTe",
        "fBqTQrg3R",
        "session_20260717-185950_GRnOcCOTe/fBqTQrg3R/fBqTQrg3R.mp4.whisperx.json",
        21,
        19,
        0,
        "c7ff2e64967909c424446382dc67e7f7c9e6b0d4d51909a6045e7f6fae718365",
        "An unrelated private and flirtatious exchange rather than cooking-task coordination.",
        ((22, "You look pretty, too."), (28, "This some bullshit, man.")),
        ranges=((11, 29),),
    ),
    group(
        "OT-N",
        "side_conversation",
        "moderate",
        "review",
        "TO_4W6nEk",
        "JprNsWvn0",
        "session_20260717-195613_TO_4W6nEk/JprNsWvn0/JprNsWvn0.mp4.whisperx.json",
        48,
        15,
        0,
        "e3fadcf0b150951201434d6c9d21923796e401a3308012145e76c277ec11f275",
        "Family plans followed by an argument with a nearby person, separated from later gameplay commentary.",
        (
            (
                4,
                "Well, Marcial knows, and dad even said he's going, and he told Marcial he was going, and Adriana.",
            ),
            (
                30,
                "I'm going to smack you in the fucking mouth because you just can't listen, can you?",
            ),
        ),
        ranges=((3, 8), (28, 36)),
    ),
    group(
        "OT-O",
        "side_conversation",
        "moderate",
        "review",
        "7vQckUpij",
        "qtOCpipki",
        "session_20260717-195851_7vQckUpij/qtOCpipki/qtOCpipki.mp4.whisperx.json",
        45,
        28,
        0,
        "ff30a57ccb3ea97c415bbe1270735821d8b8a58d4b0f9a65f3b600a9b0c50445",
        "A job, offer, and money conversation; the following unselected segment returns to the game level.",
        (
            (
                33,
                "So he said they were gonna offer me but they had too many unexpected commitments",
            ),
            (
                41,
                "OK. Well, like I said, I'm going to tell them it's not going to hurt anything to go and just see what they say.",
            ),
        ),
        ranges=((16, 18), (23, 33), (39, 52)),
    ),
    group(
        "OT-P",
        "side_conversation",
        "moderate",
        "review",
        "VR0MaNxeI",
        "Zm7cC1km-",
        "session_20260717-211838_VR0MaNxeI/Zm7cC1km-/Zm7cC1km-.mp4.whisperx.json",
        37,
        26,
        1,
        "44e52204460ccef4110a1b49585b8b6970e6c92c6e89e20cd7d20dd456837efc",
        "A Medicare/phone discussion followed by grocery-delivery and food-order conversation.",
        (
            (
                5,
                "yeah uh-huh does she have to give me the right number you know like if someone says to you oh just call medicare michael why don't you call the white house huh yeah they're talking to you",
            ),
            (22, "My cranberry juice is coming last."),
        ),
        ranges=((5, 17), (21, 34)),
    ),
    group(
        "OT-Q",
        "side_conversation",
        "moderate",
        "review",
        "w0hvdqHSM",
        "s0JmqLZ3b",
        "session_20260717-205351_w0hvdqHSM/s0JmqLZ3b/s0JmqLZ3b.mp4.whisperx.json",
        21,
        19,
        0,
        "c2de77ab98a8f6531ff054b2d9529de698e371d9f8a84e36528b8fb90fc8bed3",
        "Directions to a nearby person or pet, including standing up, opening a door, and praise.",
        ((23, "Stand up."), (32, "Yeah, they love it.")),
        ranges=((22, 40),),
    ),
    group(
        "OT-R",
        "side_conversation",
        "moderate",
        "review",
        "Rh5h4ERlv",
        "41kIQDAx2",
        "session_20260717-193550_Rh5h4ERlv/41kIQDAx2/41kIQDAx2.mp4.whisperx.json",
        212,
        12,
        0,
        "694342e9fced8870c64bfcb8d497508bdf9c79c2648e008a386fc89b589e90d6",
        "A money, car, driving, and Google side discussion before study/microphone talk resumes.",
        (
            (154, "I'd help you, but I have no way of getting money for you."),
            (164, "You have to Google this stuff, dude."),
        ),
        ranges=((154, 165),),
    ),
    group(
        "OT-S",
        "side_conversation",
        "moderate",
        "review",
        "0RsbFFA_P",
        "c2xgq8zlf",
        "session_20260717-205034_0RsbFFA_P/c2xgq8zlf/c2xgq8zlf.mp4.whisperx.json",
        21,
        9,
        0,
        "31532ed3d628479571d4b6f086fe2e10931fb6967a7e682a0eccabb1c86e3106",
        "Nearby family or child speech about a phone, brother's room, cuteness, and kittens.",
        (
            (12, "and I'm going to take your phone."),
            (21, "Oh, sneezes kittens."),
        ),
        ranges=((12, 14), (17, 22)),
    ),
    group(
        "OT-T",
        "side_conversation",
        "moderate",
        "review",
        "ZrvdjDrOf",
        "jmSrDOat8",
        "session_20260717-212205_ZrvdjDrOf/jmSrDOat8/jmSrDOat8.mp4.whisperx.json",
        45,
        7,
        0,
        "051637a236d24fb3014ffb429fd98b16fc3c9b9fd6dd42967ff0050c68fadbfd",
        "Child drop-off, dinner, and breakfast logistics immediately before speech returns to the game.",
        (
            (28, "Molly, um, and Aurora are going to get dropped off."),
            (34, "Thank you."),
        ),
        ranges=((28, 34),),
    ),
    generic_thanks_group(
        "OT-U01",
        "rjnVRWaqT",
        "ubZBfZJ8A",
        "session_20260717-181104_rjnVRWaqT/ubZBfZJ8A/ubZBfZJ8A.mp4.whisperx.json",
        4,
        (4, 5, 6),
        "084adc872cdf1d69c296b29ac01aa8db5bacc86f8e56ae3604e36c9bbb395374",
    ),
    generic_thanks_group(
        "OT-U02",
        "OH3o5dl0K",
        "6hgmgM_lb",
        "session_20260717-181301_OH3o5dl0K/6hgmgM_lb/6hgmgM_lb.mp4.whisperx.json",
        5,
        (0, 2, 3, 4),
        "b818309801bbd594748af238945dcdcd30698b9a65ec54ad838d79088e07b6fb",
    ),
    generic_thanks_group(
        "OT-U03",
        "LYgl9Xhhf",
        "46V34UYbG",
        "session_20260717-184705_LYgl9Xhhf/46V34UYbG/46V34UYbG.mp4.whisperx.json",
        6,
        (1, 3, 4),
        "9eb71bdfa958e87ff0d6d7d9a8a13e2d8cd80328ea9a69575728a90ec99dbd57",
    ),
    generic_thanks_group(
        "OT-U04",
        "mMXeND8_2",
        "ld9T3l7Ua",
        "session_20260717-185022_mMXeND8_2/ld9T3l7Ua/ld9T3l7Ua.mp4.whisperx.json",
        5,
        (12, 13, 14),
        "efdf83f5c1dbaeb07d480f7fc3c53a128cee25134f9ec257e87c8c7c8703ab22",
    ),
    generic_thanks_group(
        "OT-U05",
        "GRnOcCOTe",
        "D7SrWrXY5",
        "session_20260717-185950_GRnOcCOTe/D7SrWrXY5/D7SrWrXY5.mp4.whisperx.json",
        5,
        (1, 2, 5),
        "c662a4cb55e62780372b4819e300a25690c9016ff025a68f0aeb95fedaa30ccd",
    ),
    generic_thanks_group(
        "OT-U06",
        "JM7dHcNmL",
        "Wc4_mZnhw",
        "session_20260717-190524_JM7dHcNmL/Wc4_mZnhw/Wc4_mZnhw.mp4.whisperx.json",
        6,
        (0, 1, 2, 3, 4, 5),
        "d008f104b61f771ce8edf31ce2fa56119ae701fee4fb824d93f6157b4cb1bac6",
    ),
    generic_thanks_group(
        "OT-U07",
        "Rh5h4ERlv",
        "Q3It_4Typ",
        "session_20260717-193550_Rh5h4ERlv/Q3It_4Typ/Q3It_4Typ.mp4.whisperx.json",
        13,
        (1, 3, 4, 7, 8, 9, 10, 12, 13),
        "fda6023a86d30ab1ec7e17e9e7ffd9f2a4579d0f3be0b340a36729d492c69547",
    ),
    generic_thanks_group(
        "OT-U08",
        "tjN6eNtks",
        "0L5INbcOJ",
        "session_20260717-194536_tjN6eNtks/0L5INbcOJ/0L5INbcOJ.mp4.whisperx.json",
        12,
        (16, 20, 21, 22, 23, 24),
        "e9bfe9d170cdd33b2f3a79080ea6b445288be08ff34c5c083e9e8afee3ac0ac0",
    ),
    generic_thanks_group(
        "OT-U09",
        "jzQTUjbT6",
        "xqomun_KI",
        "session_20260717-202346_jzQTUjbT6/xqomun_KI/xqomun_KI.mp4.whisperx.json",
        4,
        (0, 1, 2, 3),
        "84deff01f1994516ca1e83d3a07d9ef1a8499dea8dbb783f2a17f56cefa330cf",
    ),
    generic_thanks_group(
        "OT-U10",
        "WJN9cLCLh",
        "o_PnQcvEu",
        "session_20260717-203412_WJN9cLCLh/o_PnQcvEu/o_PnQcvEu.mp4.whisperx.json",
        3,
        (0, 1, 2),
        "c0be322c1ad6af50f418b96232d98fe25a36d5d0a557291833f8248f2084b8ef",
    ),
    generic_thanks_group(
        "OT-U11",
        "m5GY9IZQ_",
        "7_rfG4c05",
        "session_20260717-210540_m5GY9IZQ_/7_rfG4c05/7_rfG4c05.mp4.whisperx.json",
        11,
        (1, 2, 7, 8, 10, 11),
        "013db48a849c40b52676d7f8300620400c5b06172d07b9517a429fb9a3f37542",
    ),
    generic_thanks_group(
        "OT-U12",
        "m5GY9IZQ_",
        "jJmw2-dvs",
        "session_20260717-210540_m5GY9IZQ_/jJmw2-dvs/jJmw2-dvs.mp4.whisperx.json",
        8,
        (5, 6, 9, 11),
        "b481e35220e2c6b6af87e4edc6a73247165aac48d7c0244280767ec257c0e794",
    ),
    generic_thanks_group(
        "OT-U13",
        "m5GY9IZQ_",
        "x6No2fQOQ",
        "session_20260717-210540_m5GY9IZQ_/x6No2fQOQ/x6No2fQOQ.mp4.whisperx.json",
        7,
        (2, 4, 5, 7),
        "bb4a0e44a52d5e412645dc8335560b65f3413cd43094751564cd99c3e6f1ef6b",
    ),
)

DEFAULT_EXPECTATIONS = BuildExpectations(
    group_count=33,
    segment_count=1878,
    category_group_counts=(
        ("background_media", 8),
        ("decoder_hallucination", 2),
        ("side_conversation", 10),
        ("generic_phrase_hallucination", 13),
    ),
    category_segment_counts=(
        ("background_media", 1434),
        ("decoder_hallucination", 22),
        ("side_conversation", 364),
        ("generic_phrase_hallucination", 58),
    ),
)


def index_fingerprint(indices: Iterable[int]) -> str:
    rendered = ",".join(str(index) for index in sorted(indices))
    return hashlib.sha256(rendered.encode("ascii")).hexdigest()


def parse_segment_index(value: str, context: str) -> int:
    stripped = value.strip()
    if not NONNEGATIVE_INTEGER.fullmatch(stripped):
        raise ReviewBuildError(
            f"{context}: segment_index must be a canonical non-negative integer; got {value!r}"
        )
    return int(stripped)


def validate_definitions(
    groups: Sequence[GroupDefinition],
    expectations: BuildExpectations,
) -> None:
    if len(groups) != expectations.group_count:
        raise ReviewBuildError(
            "Selector manifest group count mismatch: "
            f"expected {expectations.group_count}, found {len(groups)}"
        )
    ids = [definition.group_id for definition in groups]
    duplicate_ids = sorted(
        group_id for group_id, count in Counter(ids).items() if count > 1
    )
    if duplicate_ids:
        raise ReviewBuildError(
            "Duplicate selector group_id values: " + ", ".join(duplicate_ids)
        )

    for definition in groups:
        prefix = f"Selector {definition.group_id}"
        if definition.category not in ALLOWED_CATEGORIES:
            raise ReviewBuildError(
                f"{prefix}: unsupported category {definition.category!r}"
            )
        if definition.confidence not in ALLOWED_CONFIDENCE:
            raise ReviewBuildError(
                f"{prefix}: unsupported confidence {definition.confidence!r}"
            )
        if definition.recommendation not in ALLOWED_RECOMMENDATIONS:
            raise ReviewBuildError(
                f"{prefix}: unsupported recommendation {definition.recommendation!r}"
            )
        if definition.confidence == "strong" and definition.recommendation != "remove":
            raise ReviewBuildError(
                f"{prefix}: strong groups must recommend remove"
            )
        if (
            definition.confidence == "moderate"
            and definition.recommendation != "review"
        ):
            raise ReviewBuildError(
                f"{prefix}: moderate groups must recommend review"
            )
        selector_modes = sum(
            (
                definition.select_all,
                bool(definition.index_ranges),
                bool(definition.exact_indices),
            )
        )
        if selector_modes != 1:
            raise ReviewBuildError(
                f"{prefix}: exactly one selector mode is required"
            )
        if definition.expected_path_row_count < definition.expected_selected_count:
            raise ReviewBuildError(
                f"{prefix}: selected count exceeds path row count"
            )
        if definition.expected_selected_count <= 0:
            raise ReviewBuildError(
                f"{prefix}: expected_selected_count must be positive"
            )
        if definition.expected_primary_removed_count < 0:
            raise ReviewBuildError(
                f"{prefix}: expected_primary_removed_count cannot be negative"
            )
        if not SHA256_PATTERN.fullmatch(definition.expected_index_sha256):
            raise ReviewBuildError(
                f"{prefix}: expected_index_sha256 is not a SHA-256 digest"
            )
        if not definition.snapshots:
            raise ReviewBuildError(f"{prefix}: at least one text snapshot is required")

        previous_end = -1
        for start, end in definition.index_ranges:
            if start < 0 or end < start or start <= previous_end:
                raise ReviewBuildError(
                    f"{prefix}: index ranges must be non-negative, ordered, and disjoint"
                )
            previous_end = end
        if definition.exact_indices:
            if (
                tuple(sorted(set(definition.exact_indices)))
                != definition.exact_indices
                or definition.exact_indices[0] < 0
            ):
                raise ReviewBuildError(
                    f"{prefix}: exact indices must be unique, non-negative, and sorted"
                )
        snapshot_indices = [index for index, _text in definition.snapshots]
        if len(snapshot_indices) != len(set(snapshot_indices)):
            raise ReviewBuildError(f"{prefix}: duplicate snapshot index")
        for snapshot_index in snapshot_indices:
            if not definition.matches(snapshot_index):
                raise ReviewBuildError(
                    f"{prefix}: snapshot index {snapshot_index} is outside its selector"
                )

    declared_group_counts = Counter(
        definition.category for definition in groups
    )
    declared_segment_counts: Counter[str] = Counter()
    for definition in groups:
        declared_segment_counts[definition.category] += (
            definition.expected_selected_count
        )
    if sum(declared_segment_counts.values()) != expectations.segment_count:
        raise ReviewBuildError(
            "Selector manifest segment count mismatch: "
            f"expected {expectations.segment_count}, "
            f"declared {sum(declared_segment_counts.values())}"
        )
    if dict(declared_group_counts) != dict(expectations.category_group_counts):
        raise ReviewBuildError(
            "Selector manifest category group counts do not match expectations"
        )
    if dict(declared_segment_counts) != dict(
        expectations.category_segment_counts
    ):
        raise ReviewBuildError(
            "Selector manifest category segment counts do not match expectations"
        )


def read_source_csv(path: Path) -> tuple[list[str], list[SourceRecord]]:
    try:
        source_file = path.open("r", encoding="utf-8-sig", newline="")
    except OSError:
        raise
    with source_file:
        try:
            reader = csv.DictReader(source_file)
            fieldnames = list(reader.fieldnames or [])
            if fieldnames != SOURCE_FIELDS:
                raise ReviewBuildError(
                    f"Source CSV schema mismatch for {path}: "
                    f"expected {SOURCE_FIELDS!r}, found {fieldnames!r}"
                )
            records: list[SourceRecord] = []
            seen: dict[tuple[str, int], int] = {}
            for row in reader:
                source_line = reader.line_num
                if None in row or any(value is None for value in row.values()):
                    raise ReviewBuildError(
                        f"Source CSV line {source_line}: malformed column count"
                    )
                values = {field: row[field] for field in SOURCE_FIELDS}
                transcript_path = values["transcript_relative_path"]
                if not transcript_path:
                    raise ReviewBuildError(
                        f"Source CSV line {source_line}: empty transcript_relative_path"
                    )
                segment_index = parse_segment_index(
                    values["segment_index"], f"Source CSV line {source_line}"
                )
                key = (transcript_path, segment_index)
                if key in seen:
                    raise ReviewBuildError(
                        "Duplicate source transcript key "
                        f"{transcript_path}#{segment_index} at lines "
                        f"{seen[key]} and {source_line}"
                    )
                seen[key] = source_line
                records.append(SourceRecord(source_line, values, segment_index))
        except csv.Error as error:
            raise ReviewBuildError(f"Unreadable source CSV {path}: {error}") from error
    return fieldnames, records


def read_primary_decisions(
    path: Path,
    source_keys: set[tuple[str, int]],
) -> tuple[dict[tuple[str, int], str], int]:
    with path.open("r", encoding="utf-8-sig", newline="") as decisions_file:
        try:
            reader = csv.DictReader(decisions_file)
            fieldnames = list(reader.fieldnames or [])
            if fieldnames != PRIMARY_DECISION_FIELDS:
                raise ReviewBuildError(
                    f"Primary decisions schema mismatch for {path}: "
                    f"expected {PRIMARY_DECISION_FIELDS!r}, found {fieldnames!r}"
                )
            decisions: dict[tuple[str, int], str] = {}
            review_ids: dict[str, int] = {}
            for row in reader:
                source_line = reader.line_num
                if None in row or any(value is None for value in row.values()):
                    raise ReviewBuildError(
                        f"Primary decisions line {source_line}: malformed column count"
                    )
                review_id = row["review_id"].strip()
                if not review_id:
                    raise ReviewBuildError(
                        f"Primary decisions line {source_line}: empty review_id"
                    )
                if review_id in review_ids:
                    raise ReviewBuildError(
                        f"Duplicate review_id {review_id!r} at lines "
                        f"{review_ids[review_id]} and {source_line}"
                    )
                review_ids[review_id] = source_line
                transcript_path = row["transcript_relative_path"]
                if not transcript_path:
                    raise ReviewBuildError(
                        f"Primary decisions line {source_line}: empty transcript path"
                    )
                segment_index = parse_segment_index(
                    row["segment_index"],
                    f"Primary decisions line {source_line}",
                )
                decision = row["decision"].strip().casefold()
                if decision not in ALLOWED_DECISIONS:
                    raise ReviewBuildError(
                        f"Primary decisions line {source_line}: unsupported "
                        f"decision {row['decision']!r}"
                    )
                key = (transcript_path, segment_index)
                if key in decisions:
                    raise ReviewBuildError(
                        "Duplicate primary decision key "
                        f"{transcript_path}#{segment_index}"
                    )
                if key not in source_keys:
                    raise ReviewBuildError(
                        "Stale primary decision references a source row that "
                        f"does not exist: {transcript_path}#{segment_index}"
                    )
                decisions[key] = decision
        except csv.Error as error:
            raise ReviewBuildError(
                f"Unreadable primary decisions CSV {path}: {error}"
            ) from error
    remove_count = sum(decision == "remove" for decision in decisions.values())
    return decisions, remove_count


def decimal_value(value: str, context: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as error:
        raise ReviewBuildError(
            f"{context}: expected a finite decimal, got {value!r}"
        ) from error
    if not parsed.is_finite():
        raise ReviewBuildError(
            f"{context}: expected a finite decimal, got {value!r}"
        )
    return parsed


def integer_value(value: str, context: str) -> int:
    stripped = value.strip()
    if not re.fullmatch(r"-?[0-9]+", stripped):
        raise ReviewBuildError(
            f"{context}: expected an integer, got {value!r}"
        )
    return int(stripped)


def compressed_ranges(values: Iterable[int]) -> str:
    ordered = sorted(set(values))
    if not ordered:
        return ""
    rendered: list[str] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        rendered.append(
            str(start) if start == previous else f"{start}-{previous}"
        )
        start = previous = value
    rendered.append(str(start) if start == previous else f"{start}-{previous}")
    return ";".join(rendered)


def joined_values(records: Sequence[SourceRecord], field: str) -> str:
    return ";".join(
        sorted({record.values[field] for record in records if record.values[field]})
    )


def value_sort_key(value: str) -> tuple[int, int | str]:
    stripped = value.strip()
    if re.fullmatch(r"-?[0-9]+", stripped):
        return (0, int(stripped))
    return (1, value)


def make_group_row(
    definition: GroupDefinition,
    matched_count: int,
    removed_count: int,
    selected: Sequence[SourceRecord],
) -> dict[str, Any]:
    first_recording = min(
        selected,
        key=lambda record: (
            decimal_value(
                record.values["recording_start_sec"],
                f"{definition.group_id} recording_start_sec",
            ),
            record.source_csv_line,
        ),
    )
    last_recording = max(
        selected,
        key=lambda record: (
            decimal_value(
                record.values["recording_end_sec"],
                f"{definition.group_id} recording_end_sec",
            ),
            -record.source_csv_line,
        ),
    )
    first_absolute = min(
        selected,
        key=lambda record: integer_value(
            record.values["absolute_start_ns"],
            f"{definition.group_id} absolute_start_ns",
        ),
    )
    last_absolute = max(
        selected,
        key=lambda record: integer_value(
            record.values["absolute_end_ns"],
            f"{definition.group_id} absolute_end_ns",
        ),
    )
    snapshot_lookup = {
        record.segment_index: record.values["text"] for record in selected
    }
    representatives = [
        {
            "segment_index": index,
            "text": snapshot_lookup[index],
        }
        for index, _expected_text in definition.snapshots
    ]
    grids = sorted(
        {record.values["task_grid"] for record in selected},
        key=value_sort_key,
    )
    assets = sorted(
        {record.values["task_asset"] for record in selected if record.values["task_asset"]}
    )
    return {
        "group_id": definition.group_id,
        "category": definition.category,
        "confidence": definition.confidence,
        "recommendation": definition.recommendation,
        "study_ids": joined_values(selected, "study_id"),
        "study_room_id": definition.study_room_id,
        "participant_ids": joined_values(selected, "participant_id"),
        "participant_session_ids": joined_values(
            selected, "participant_session_id"
        ),
        "publisher_identity": definition.publisher_identity,
        "media_relative_paths": joined_values(selected, "media_relative_path"),
        "transcript_relative_path": definition.transcript_relative_path,
        "selector_expression": definition.selector_expression,
        "expected_path_row_count": definition.expected_path_row_count,
        "selector_matched_row_count": matched_count,
        "primary_removed_count": removed_count,
        "selected_segment_count": len(selected),
        "selected_index_sha256": index_fingerprint(
            record.segment_index for record in selected
        ),
        "selected_segment_index_ranges": compressed_ranges(
            record.segment_index for record in selected
        ),
        "source_csv_line_ranges": compressed_ranges(
            record.source_csv_line for record in selected
        ),
        "recording_start_sec_min": first_recording.values[
            "recording_start_sec"
        ],
        "recording_end_sec_max": last_recording.values["recording_end_sec"],
        "absolute_start_ns_min": first_absolute.values["absolute_start_ns"],
        "absolute_end_ns_max": last_absolute.values["absolute_end_ns"],
        "absolute_start_utc_min": first_absolute.values["absolute_start_utc"],
        "absolute_end_utc_max": last_absolute.values["absolute_end_utc"],
        "task_grids": ";".join(grids),
        "task_assets": ";".join(assets),
        "rationale": definition.rationale,
        "representative_texts": json.dumps(
            representatives,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    }


def build_review_rows(
    source_records: Sequence[SourceRecord],
    decisions: dict[tuple[str, int], str],
    groups: Sequence[GroupDefinition] = DEFAULT_GROUPS,
    expectations: BuildExpectations = DEFAULT_EXPECTATIONS,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, int],
    dict[str, int],
]:
    validate_definitions(groups, expectations)
    by_path: dict[str, list[SourceRecord]] = defaultdict(list)
    for record in source_records:
        by_path[record.transcript_relative_path].append(record)

    claimed_selector_keys: dict[tuple[str, int], str] = {}
    selected_with_groups: list[tuple[SourceRecord, str]] = []
    group_rows: list[dict[str, Any]] = []
    category_group_counts: Counter[str] = Counter()
    category_segment_counts: Counter[str] = Counter()

    for definition in sorted(groups, key=lambda item: item.group_id):
        path_records = by_path.get(definition.transcript_relative_path, [])
        if len(path_records) != definition.expected_path_row_count:
            raise ReviewBuildError(
                f"Selector {definition.group_id}: transcript path row-count "
                f"snapshot mismatch for {definition.transcript_relative_path}; "
                f"expected {definition.expected_path_row_count}, "
                f"found {len(path_records)}"
            )
        path_by_index = {
            record.segment_index: record for record in path_records
        }
        for snapshot_index, expected_text in definition.snapshots:
            snapshot_record = path_by_index.get(snapshot_index)
            if snapshot_record is None:
                raise ReviewBuildError(
                    f"Selector {definition.group_id}: snapshot segment "
                    f"{snapshot_index} is missing"
                )
            actual_text = snapshot_record.values["text"]
            if actual_text != expected_text:
                raise ReviewBuildError(
                    f"Selector {definition.group_id}: text snapshot mismatch "
                    f"at segment {snapshot_index}; expected {expected_text!r}, "
                    f"found {actual_text!r}"
                )
        matched = [
            record
            for record in path_records
            if definition.matches(record.segment_index)
        ]
        expected_matched = (
            definition.expected_selected_count
            + definition.expected_primary_removed_count
        )
        if len(matched) != expected_matched:
            raise ReviewBuildError(
                f"Selector {definition.group_id}: exact index selector mismatch; "
                f"expected {expected_matched} matching source rows, "
                f"found {len(matched)}"
            )
        for record in matched:
            previous_group = claimed_selector_keys.get(record.key)
            if previous_group is not None:
                raise ReviewBuildError(
                    f"Selector overlap for {record.transcript_relative_path}"
                    f"#{record.segment_index}: {previous_group} and "
                    f"{definition.group_id}"
                )
            claimed_selector_keys[record.key] = definition.group_id

        removed = [
            record
            for record in matched
            if decisions.get(record.key) == "remove"
        ]
        if len(removed) != definition.expected_primary_removed_count:
            raise ReviewBuildError(
                f"Selector {definition.group_id}: primary-removal snapshot "
                f"mismatch; expected {definition.expected_primary_removed_count}, "
                f"found {len(removed)}"
            )
        selected = [
            record
            for record in matched
            if decisions.get(record.key) != "remove"
        ]
        if len(selected) != definition.expected_selected_count:
            raise ReviewBuildError(
                f"Selector {definition.group_id}: selected count mismatch; "
                f"expected {definition.expected_selected_count}, "
                f"found {len(selected)}"
            )
        actual_fingerprint = index_fingerprint(
            record.segment_index for record in selected
        )
        if actual_fingerprint != definition.expected_index_sha256:
            raise ReviewBuildError(
                f"Selector {definition.group_id}: exact selected-index "
                f"fingerprint mismatch; expected "
                f"{definition.expected_index_sha256}, found {actual_fingerprint}"
            )
        for record in selected:
            if record.values["study_room_id"] != definition.study_room_id:
                raise ReviewBuildError(
                    f"Selector {definition.group_id}: room snapshot mismatch "
                    f"at segment {record.segment_index}"
                )
            if (
                record.values["publisher_identity"]
                != definition.publisher_identity
            ):
                raise ReviewBuildError(
                    f"Selector {definition.group_id}: publisher snapshot "
                    f"mismatch at segment {record.segment_index}"
                )
            if (
                definition.required_text
                and record.values["text"] != definition.required_text
            ):
                raise ReviewBuildError(
                    f"Selector {definition.group_id}: expected every selected "
                    f"row to equal {definition.required_text!r}; segment "
                    f"{record.segment_index} is {record.values['text']!r}"
                )
            selected_with_groups.append((record, definition.group_id))

        group_rows.append(
            make_group_row(definition, len(matched), len(removed), selected)
        )
        category_group_counts[definition.category] += 1
        category_segment_counts[definition.category] += len(selected)

    if len(selected_with_groups) != expectations.segment_count:
        raise ReviewBuildError(
            "Selected segment count mismatch: "
            f"expected {expectations.segment_count}, "
            f"found {len(selected_with_groups)}"
        )
    if dict(category_group_counts) != dict(
        expectations.category_group_counts
    ):
        raise ReviewBuildError("Actual category group counts do not match expectations")
    if dict(category_segment_counts) != dict(
        expectations.category_segment_counts
    ):
        raise ReviewBuildError(
            "Actual category segment counts do not match expectations"
        )

    segment_rows = [
        {
            "group_id": group_id,
            "source_csv_line": record.source_csv_line,
            **record.values,
        }
        for record, group_id in sorted(
            selected_with_groups,
            key=lambda item: item[0].source_csv_line,
        )
    ]
    return (
        group_rows,
        segment_rows,
        dict(category_group_counts),
        dict(category_segment_counts),
    )


def output_paths(output_dir: Path) -> tuple[Path, Path, Path]:
    return (
        output_dir / GROUPS_FILENAME,
        output_dir / SEGMENTS_FILENAME,
        output_dir / DECISIONS_FILENAME,
    )


def validate_output_preflight(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise ReviewBuildError(
            f"Output path exists but is not a directory: {output_dir}"
        )
    targets = output_paths(output_dir)
    invalid = [path for path in targets if path.exists() and not path.is_file()]
    if invalid:
        raise ReviewBuildError(
            "Output targets must be regular files: "
            + ", ".join(str(path) for path in invalid)
        )
    if not overwrite:
        existing = [path for path in targets if path.exists()]
        if existing:
            raise FileExistsError(
                "Off-task review output already exists: "
                + ", ".join(str(path) for path in existing)
                + ". Re-run with --overwrite to replace all three files."
            )


def stage_csv(
    output_dir: Path,
    target: Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict[str, Any]],
) -> Path:
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=output_dir,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_name = output_file.name
            writer = csv.DictWriter(
                output_file,
                fieldnames=list(fieldnames),
                extrasaction="raise",
            )
            writer.writeheader()
            writer.writerows(rows)
            output_file.flush()
            os.fsync(output_file.fileno())
        return Path(temporary_name)
    except Exception:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
        raise


def commit_outputs(
    output_dir: Path,
    source_fields: Sequence[str],
    group_rows: list[dict[str, Any]],
    segment_rows: list[dict[str, Any]],
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = output_paths(output_dir)
    decision_rows = [
        {
            "group_id": row["group_id"],
            "decision": "",
            "decision_reason": "",
            "decided_by": "",
            "decided_at_utc": "",
        }
        for row in group_rows
    ]
    staged: list[Path] = []
    backups: dict[Path, Path] = {}
    replaced: list[Path] = []
    try:
        staged.append(
            stage_csv(output_dir, targets[0], GROUP_FIELDS, group_rows)
        )
        staged.append(
            stage_csv(
                output_dir,
                targets[1],
                ["group_id", "source_csv_line", *source_fields],
                segment_rows,
            )
        )
        staged.append(
            stage_csv(
                output_dir,
                targets[2],
                DECISION_OUTPUT_FIELDS,
                decision_rows,
            )
        )
        for target in targets:
            if not target.exists():
                continue
            with tempfile.NamedTemporaryFile(
                dir=output_dir,
                prefix=f".{target.name}.",
                suffix=".backup",
                delete=False,
            ) as backup_file:
                backup_path = Path(backup_file.name)
            try:
                shutil.copy2(target, backup_path)
            except Exception:
                backup_path.unlink(missing_ok=True)
                raise
            backups[target] = backup_path
        for staged_path, target in zip(staged, targets):
            os.replace(staged_path, target)
            replaced.append(target)
    except Exception as commit_error:
        rollback_errors: list[str] = []
        for target in reversed(replaced):
            backup_path = backups.get(target)
            try:
                if backup_path is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup_path, target)
            except Exception as rollback_error:  # pragma: no cover
                rollback_errors.append(f"{target}: {rollback_error}")
        if rollback_errors:
            raise ReviewBuildError(
                "Off-task review commit failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from commit_error
        raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        for path in backups.values():
            path.unlink(missing_ok=True)
    return targets


def run_builder(
    source_transcript_csv: Path,
    primary_decisions_csv: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
    groups: Sequence[GroupDefinition] = DEFAULT_GROUPS,
    expectations: BuildExpectations = DEFAULT_EXPECTATIONS,
) -> BuildSummary:
    validate_output_preflight(output_dir, overwrite)
    source_fields, source_records = read_source_csv(source_transcript_csv)
    source_keys = {record.key for record in source_records}
    decisions, primary_remove_count = read_primary_decisions(
        primary_decisions_csv,
        source_keys,
    )
    (
        group_rows,
        segment_rows,
        category_group_counts,
        category_segment_counts,
    ) = build_review_rows(
        source_records,
        decisions,
        groups=groups,
        expectations=expectations,
    )
    targets = commit_outputs(
        output_dir,
        source_fields,
        group_rows,
        segment_rows,
    )
    return BuildSummary(
        group_count=len(group_rows),
        segment_count=len(segment_rows),
        category_group_counts=category_group_counts,
        category_segment_counts=category_segment_counts,
        primary_remove_count=primary_remove_count,
        output_paths=targets,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build grouped manual-review CSVs for conservative off-task "
            "transcript candidates."
        )
    )
    parser.add_argument("source_transcript_csv", type=Path)
    parser.add_argument("primary_decisions_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace all three existing review CSVs atomically.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_builder(
        args.source_transcript_csv,
        args.primary_decisions_csv,
        args.output_dir,
        overwrite=args.overwrite,
    )
    category_text = ", ".join(
        f"{category}={summary.category_segment_counts[category]}"
        for category in sorted(summary.category_segment_counts)
    )
    print(
        "Off-task review summary: "
        f"groups={summary.group_count}, "
        f"segments={summary.segment_count}, "
        f"primary_removes={summary.primary_remove_count}, "
        f"{category_text}"
    )
    for path in summary.output_paths:
        print(f"Wrote: {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ReviewBuildError, FileExistsError, OSError) as fatal_error:
        print(f"ERROR: {fatal_error}", file=sys.stderr)
        raise SystemExit(2) from fatal_error
