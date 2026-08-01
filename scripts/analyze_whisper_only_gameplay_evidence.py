#!/usr/bin/env python3
"""Analyze gameplay evidence in rooms where only WhisperX detects speech.

This is a focused follow-up to ``compare_vibevoice_whisperx.py``. It combines
exact hotword counts with explicit, manually assigned text-only assessments of
audible-speech plausibility and Overcooked-like gameplay relevance.
"""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
HOTWORD_FORMS = {
    "onion": {"onion", "onions"},
    "soup": {"soup", "soups"},
    "steak": {"steak", "steaks"},
    "bear": {"bear", "bears"},
    "cat": {"cat", "cats"},
    "wolf": {"wolf", "wolves"},
    "fox": {"fox", "foxes"},
    "pot": {"pot", "pots"},
}
GAMEPLAY_FORMS = {
    "plate",
    "plates",
    "cut",
    "chop",
    "chopping",
    "cook",
    "cooking",
    "order",
    "orders",
    "serve",
    "served",
    "deliver",
    "delivering",
    "game",
    "glitching",
    "move",
    "stuck",
    "ingredient",
    "ingredients",
    "kitchen",
    "progress",
    "carrying",
}
GENERIC_FORMS = {"thank", "you", "okay", "oh", "hello", "sorry", "so"}


@dataclass(frozen=True)
class Assessment:
    audible_speech: str
    gameplay_relevance: str
    rationale: str


# These judgments come from manual inspection of each Whisper-positive track's
# complete target-window transcript. They intentionally distinguish coherent
# audible speech from speech that is specifically about gameplay.
MANUAL_ASSESSMENTS: dict[tuple[str, str], Assessment] = {
    ("session_20260717-182046_FJo7npG26", "PNevowOMh"): Assessment(
        "Low", "Low", "Only “Thank you”; insufficient context."
    ),
    ("session_20260717-182046_FJo7npG26", "ZmWkYo1x-"): Assessment(
        "High",
        "Moderate",
        "Coherent interactive speech mentions knowing what to do, carrying, "
        "a box, and a game, but no cooking hotwords.",
    ),
    ("session_20260717-182046_FJo7npG26", "vb4B-qdXV"): Assessment(
        "High",
        "None",
        "Long coherent speech, but content centers on cars, videos, a wedding, "
        "and other off-task topics; likely background media/conversation.",
    ),
    ("session_20260717-203832_NaJ7mkBdD", "436oI0Ndk"): Assessment(
        "Moderate",
        "Moderate",
        "Short but contextual speech references a plate and a previous session.",
    ),
    ("session_20260717-203832_NaJ7mkBdD", "Je3Nyw9o2"): Assessment(
        "Moderate",
        "High",
        "“Somebody's got to get their steaks” is a direct team-task utterance.",
    ),
    ("session_20260717-203832_NaJ7mkBdD", "fZNcew5UG"): Assessment(
        "Low", "Low", "Only greetings, thanks, and an apology."
    ),
    ("session_20260717-203832_NaJ7mkBdD", "jCKIAvZvA"): Assessment(
        "High",
        "High",
        "Explicit game coordination: game glitching, plate, onion, cut it "
        "first, and getting stuck.",
    ),
    ("session_20260723-171426_fSD0GoXhr", "-c75R8a55"): Assessment(
        "Low", "Low", "Only “Thank you” and “Sorry.”"
    ),
    ("session_20260723-171426_fSD0GoXhr", "1jvR4bQJd"): Assessment(
        "Low", "Low", "Only “Thank you.”"
    ),
    ("session_20260723-171426_fSD0GoXhr", "99TH51Ssj"): Assessment(
        "High",
        "None",
        "Coherent speech/song-like lyrics, but no cooking or game coordination; "
        "likely background media.",
    ),
    ("session_20260723-171426_fSD0GoXhr", "fsLyl0Vwu"): Assessment(
        "Low",
        "Low",
        "Mostly repeated thanks and an incoherent phrase; possible ASR artifact.",
    ),
    ("session_20260723-172359_UlrRepXO_", "Khyk10f9p"): Assessment(
        "Moderate",
        "Moderate",
        "Mentions steak, whether teammates can hear, lack of success, and an "
        "ambiguous “feeding the snake,” mixed with repeated thanks.",
    ),
    ("session_20260723-172359_UlrRepXO_", "y2G_HFX6H"): Assessment(
        "Low", "Low", "Only repeated “Thank you.”"
    ),
    ("session_20260723-173241_Kv3UdLPPK", "1JTQ7PQhj"): Assessment(
        "Low", "Low", "Only “Hello” and “you.”"
    ),
    ("session_20260723-173241_Kv3UdLPPK", "FCuoKFjAu"): Assessment(
        "High",
        "None",
        "Appears to capture an automated front-door motion notification, not "
        "gameplay conversation.",
    ),
    ("session_20260723-173241_Kv3UdLPPK", "HAM3aFX8q"): Assessment(
        "Low", "Low", "Only repeated “Thank you.”"
    ),
    ("session_20260723-173241_Kv3UdLPPK", "VRTTlEak0"): Assessment(
        "Low",
        "Low",
        "Repeated “Thank you” plus “Thanks for watching”; likely generic "
        "decoding/background-media text.",
    ),
    ("session_20260723-190059_OKJA_efXH", "Nht-aLHEw"): Assessment(
        "Moderate",
        "High",
        "“Someone took my steak” is short but strongly consistent with shared "
        "Overcooked-like gameplay.",
    ),
    ("session_20260723-190059_OKJA_efXH", "Nrtb3k1Xm"): Assessment(
        "Low", "Low", "Only “Thank you.”"
    ),
    ("session_20260723-190059_OKJA_efXH", "e2zENwSJi"): Assessment(
        "Low", "Low", "Only repeated “Thank you.”"
    ),
    ("session_20260723-191844_T5rgzmUBY", "8yTQLhxnB"): Assessment(
        "High",
        "High",
        "Strong direct evidence: wolf player role, onion, steak, progress, "
        "moving, and checking whether an item is done.",
    ),
    ("session_20260723-191844_T5rgzmUBY", "Myty_SCuO"): Assessment(
        "High",
        "None",
        "Long coherent immigration/history discussion with no task hotwords; "
        "likely background media or off-task conversation.",
    ),
    ("session_20260723-191844_T5rgzmUBY", "qo9bC7jpx"): Assessment(
        "Low", "Low", "Only “No,” “Thank you,” and “Morning.”"
    ),
    ("session_20260723-195105_Nnox74Yxk", "-Zpp2Tj1c"): Assessment(
        "Low", "Low", "Only repeated “Thank you.”"
    ),
    ("session_20260723-195105_Nnox74Yxk", "CP3PghqeM"): Assessment(
        "Low", "Low", "Eight repetitions of “Thank you.”"
    ),
    ("session_20260723-195105_Nnox74Yxk", "hE6TpgrgI"): Assessment(
        "High",
        "None",
        "Coherent speech mentions gaming, but the conversation is about dried "
        "treats and food for a pet rather than game coordination.",
    ),
    ("session_20260723-203907_9mIaknYSH", "0_WNsLsjN"): Assessment(
        "Low", "Low", "Only “Thank you. So,”"
    ),
    ("session_20260723-203907_9mIaknYSH", "y9yegTK7V"): Assessment(
        "Low", "Low", "Only “Thank you.”"
    ),
}


ROOM_ASSESSMENTS = {
    "session_20260717-182046_FJo7npG26": (
        "Possible / mixed",
        "One track plausibly reflects game interaction, but the 2,709-word "
        "dominant track is coherent off-task material and no requested "
        "hotwords occur.",
    ),
    "session_20260717-203832_NaJ7mkBdD": (
        "High",
        "Multiple players contribute mutually reinforcing gameplay evidence: "
        "steak, onion, plate, cutting, game glitching, and getting stuck.",
    ),
    "session_20260723-171426_fSD0GoXhr": (
        "Low",
        "No hotwords or cooking actions; evidence is mostly generic thanks, "
        "incoherent text, and song-like/background material.",
    ),
    "session_20260723-172359_UlrRepXO_": (
        "Moderate",
        "One player mentions steak and interaction/failure cues, but the text "
        "is short and contains many generic repeated phrases.",
    ),
    "session_20260723-173241_Kv3UdLPPK": (
        "Very low",
        "No hotwords or task actions; outputs are generic repetitions, a smart "
        "door notification, and “Thanks for watching.”",
    ),
    "session_20260723-190059_OKJA_efXH": (
        "Moderate",
        "“Someone took my steak” is highly game-consistent, but it is the only "
        "substantive five-word utterance in an 11-word room transcript.",
    ),
    "session_20260723-191844_T5rgzmUBY": (
        "High but mixed",
        "One player has strong wolf/onion/steak coordination, while the "
        "1,849-word dominant track is an unrelated history discussion.",
    ),
    "session_20260723-195105_Nnox74Yxk": (
        "Low",
        "No requested hotwords; most output is repeated thanks, and the only "
        "coherent track discusses pet treats rather than game tasks.",
    ),
    "session_20260723-203907_9mIaknYSH": (
        "Very low",
        "Only five generic words across two players and no hotwords.",
    ),
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("room_metrics_csv", type=Path)
    parser.add_argument("track_grid_metrics_csv", type=Path)
    parser.add_argument("recording_info_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        return list(csv.DictReader(input_file))


def words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    return WORD_RE.findall(normalized)


def excerpt(text: str, limit: int = 190) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 1].rstrip() + "…"


def hotword_counts(tokens: list[str]) -> dict[str, int]:
    return {
        hotword: sum(token in forms for token in tokens)
        for hotword, forms in HOTWORD_FORMS.items()
    }


def markdown_escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "WHISPER_ONLY_GAMEPLAY_HOTWORD_REPORT.md"
    csv_path = args.output_dir / "whisper_only_room_player_hotwords.csv"
    existing = [path for path in (report_path, csv_path) if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            "error: outputs exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    room_rows = read_csv(args.room_metrics_csv)
    target_rooms = {
        row["room_name"]
        for row in room_rows
        if int(row["vibe_detected_track_count"]) == 0
        and int(row["whisper_detected_track_count"]) > 0
    }
    track_rows = [
        row
        for row in read_csv(args.track_grid_metrics_csv)
        if row["room_name"] in target_rooms
    ]
    recording_rows = {
        (row["room_name"], row["publisher_identity"]): row
        for row in read_csv(args.recording_info_csv)
        if row["room_name"] in target_rooms
    }

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in track_rows:
        grouped[(row["room_name"], row["publisher_identity"])].append(row)

    output_rows: list[dict[str, Any]] = []
    for key, rows_for_player in sorted(grouped.items()):
        room_name, publisher = key
        ordered = sorted(rows_for_player, key=lambda row: int(row["task_start_ns"]))
        text = " ".join(row["whisper_text"] for row in ordered).strip()
        tokens = words(text)
        counts = hotword_counts(tokens)
        detected = bool(tokens)
        assessment = MANUAL_ASSESSMENTS.get(key)
        if detected and assessment is None:
            raise SystemExit(f"error: missing manual assessment for {key}")
        metadata = recording_rows[key]
        gameplay_hits = sum(token in GAMEPLAY_FORMS for token in tokens)
        generic_hits = sum(token in GENERIC_FORMS for token in tokens)
        output_rows.append(
            {
                "study_date": metadata["study_date"],
                "room_id": metadata["study_room_id"],
                "room_name": room_name,
                "publisher_identity": publisher,
                "participant_id": metadata["participant_id"],
                "participant_session_id": metadata["participant_session_id"],
                "preset_id": metadata["preset_id"],
                "vibe_transcript_status": metadata["transcript_status"],
                "whisper_detected_speech": detected,
                "whisper_word_count": len(tokens),
                "whisper_assigned_segment_count": sum(
                    int(row["whisper_assigned_segment_count"])
                    for row in ordered
                ),
                "whisper_low_confidence_segment_count": sum(
                    int(row["whisper_low_confidence_segment_count"])
                    for row in ordered
                ),
                "whisper_punctuation_only_segment_count": sum(
                    int(row["whisper_punctuation_only_segment_count"])
                    for row in ordered
                ),
                "whisper_speech_grids": ";".join(
                    str(row["grid"])
                    for row in ordered
                    if row["whisper_detected_speech"] == "True"
                ),
                **{f"{hotword}_count": counts[hotword] for hotword in HOTWORD_FORMS},
                "hotword_total": sum(counts.values()),
                "distinct_hotword_count": sum(value > 0 for value in counts.values()),
                "other_gameplay_indicator_count": gameplay_hits,
                "generic_token_count": generic_hits,
                "generic_token_fraction": (
                    f"{generic_hits / len(tokens):.3f}" if tokens else ""
                ),
                "audible_speech_plausibility": (
                    assessment.audible_speech if assessment else "No speech"
                ),
                "gameplay_relevance": (
                    assessment.gameplay_relevance if assessment else "No speech"
                ),
                "manual_rationale": assessment.rationale if assessment else "",
                "whisper_excerpt": excerpt(text),
                "whisper_text": text,
            }
        )

    detected_rows = [row for row in output_rows if row["whisper_detected_speech"]]
    if set(MANUAL_ASSESSMENTS) != {
        (row["room_name"], row["publisher_identity"]) for row in detected_rows
    }:
        raise SystemExit("error: manual assessment keys do not match detected tracks")

    room_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in output_rows:
        room_grouped[row["room_name"]].append(row)
    aggregate_hotwords = Counter()
    for row in detected_rows:
        for hotword in HOTWORD_FORMS:
            aggregate_hotwords[hotword] += int(row[f"{hotword}_count"])
    assessment_counts = Counter(
        row["gameplay_relevance"] for row in detected_rows
    )
    audible_counts = Counter(
        row["audible_speech_plausibility"] for row in detected_rows
    )
    assigned_segments = sum(
        int(row["whisper_assigned_segment_count"]) for row in output_rows
    )
    low_confidence_segments = sum(
        int(row["whisper_low_confidence_segment_count"]) for row in output_rows
    )

    lines = [
        "# Whisper-only rooms: hotwords and gameplay-conversation evidence",
        "",
        "## Bottom line",
        "",
        (
            f"There are **{len(target_rooms)} rooms** where VibeVoice detects no "
            f"qualifying speech but WhisperX detects speech. They contain "
            f"**{len(output_rows)} eligible player tracks**, of which "
            f"**{len(detected_rows)}** have WhisperX lexical speech."
        ),
        "",
        (
            "Only **5 of 28 Whisper-positive players** contain at least one "
            "requested hotword. Across all nine rooms the exact, "
            "plural-normalized counts are: "
            + ", ".join(
                f"**{hotword}={aggregate_hotwords[hotword]}**"
                for hotword in HOTWORD_FORMS
            )
            + "."
        ),
        "",
        (
            "The strongest gameplay evidence is concentrated in "
            "`NaJ7mkBdD` and player `8yTQLhxnB` in `T5rgzmUBY`. "
            "`UlrRepXO_` and `OKJA_efXH` have plausible but sparse evidence. "
            "Several other outputs are more consistent with generic ASR "
            "phrases, automated/background audio, or coherent off-task media "
            "than with gameplay coordination."
        ),
        "",
        (
            "Manual text review rates **"
            f"{assessment_counts['High'] + assessment_counts['Moderate']} of "
            f"{len(detected_rows)} players** as high or moderate in gameplay "
            f"relevance ({assessment_counts['High']} high, "
            f"{assessment_counts['Moderate']} moderate). It rates "
            f"{audible_counts['High'] + audible_counts['Moderate']} players as "
            "high or moderate for coherent audible speech, including off-task "
            "or background material. "
            f"{low_confidence_segments}/{assigned_segments} assigned WhisperX "
            "segments have `avg_logprob < -1` "
            f"({100 * low_confidence_segments / assigned_segments:.1f}%); "
            "this confidence flag alone "
            "cannot distinguish genuine speech from generic hallucinations."
        ),
        "",
        "## How likelihood was assessed",
        "",
        "- Hotwords are exact token matches after lowercasing and include plural "
        "variants: onion(s), soup(s), steak(s), bear(s), cat(s), wolf/wolves, "
        "fox(es), and pot(s).",
        "- `audible_speech_plausibility` asks whether the text looks like "
        "coherent audible language rather than a short generic decoding "
        "artifact. High plausibility can still be background media.",
        "- `gameplay_relevance` asks whether the words specifically support "
        "Overcooked-like play: ingredients, animal role names, plates, cutting, "
        "movement, progress, or team coordination.",
        "- The likelihood ratings are text-only judgments, not probabilities. "
        "Audio review is necessary to determine whether speech was actually "
        "audible, who produced it, and whether generic phrases are hallucinated.",
        "",
        "## Room-level assessment",
        "",
        "| Room | Players W+/all | W words | Hotwords | Gameplay likelihood | Interpretation |",
        "|---|---:|---:|---|---|---|",
    ]
    for room_name in sorted(room_grouped):
        rows = room_grouped[room_name]
        positives = [row for row in rows if row["whisper_detected_speech"]]
        room_counts = {
            hotword: sum(int(row[f"{hotword}_count"]) for row in positives)
            for hotword in HOTWORD_FORMS
        }
        hot_display = ", ".join(
            f"{hotword}={count}"
            for hotword, count in room_counts.items()
            if count
        ) or "none"
        likelihood, interpretation = ROOM_ASSESSMENTS[room_name]
        lines.append(
            f"| {markdown_escape(room_name)} | {len(positives)}/{len(rows)} | "
            f"{sum(int(row['whisper_word_count']) for row in positives)} | "
            f"{hot_display} | {likelihood} | "
            f"{markdown_escape(interpretation)} |"
        )

    lines.extend(
        [
            "",
            "## Player-level details",
            "",
            "Every Whisper-positive player is listed below. Whisper-silent "
            "eligible players are listed after each table and remain available "
            "in the CSV appendix.",
            "",
        ]
    )
    for room_name in sorted(room_grouped):
        rows = room_grouped[room_name]
        positives = [row for row in rows if row["whisper_detected_speech"]]
        silent = [row for row in rows if not row["whisper_detected_speech"]]
        likelihood, interpretation = ROOM_ASSESSMENTS[room_name]
        lines.extend(
            [
                f"### {room_name}",
                "",
                f"Room assessment: **{likelihood}** — {interpretation}",
                "",
                "| Player | Participant ID | Preset | Vibe status | Words | Hotwords | Audible speech | Gameplay | Evidence |",
                "|---|---|---:|---|---:|---|---|---|---|",
            ]
        )
        for row in positives:
            hot_display = ", ".join(
                f"{hotword}={row[f'{hotword}_count']}"
                for hotword in HOTWORD_FORMS
                if int(row[f"{hotword}_count"])
            ) or "none"
            lines.append(
                f"| {markdown_escape(row['publisher_identity'])} | "
                f"{markdown_escape(row['participant_id'])} | "
                f"{row['preset_id']} | {row['vibe_transcript_status']} | "
                f"{row['whisper_word_count']} | {hot_display} | "
                f"{row['audible_speech_plausibility']} | "
                f"{row['gameplay_relevance']} | "
                f"{markdown_escape(row['manual_rationale'])} |"
            )
        if silent:
            lines.extend(
                [
                    "",
                    "Whisper-silent eligible players: "
                    + ", ".join(
                        f"`{row['publisher_identity']}` "
                        f"(participant `{row['participant_id']}`, "
                        f"preset {row['preset_id']})"
                        for row in silent
                    )
                    + ".",
                ]
            )
        lines.append("")

    lines.extend(
        [
            "## Important interpretation details",
            "",
            "- Exact hotword absence is not proof of no gameplay. For example, "
            "`436oI0Ndk` says “I gave you a plate,” and `ZmWkYo1x-` mentions "
            "carrying and a game without using a requested hotword.",
            "- WhisperX sometimes renders likely domain words as homophones. In "
            "`NaJ7mkBdD`, `jCKIAvZvA` also says “Got a stick” and “Top stake,” "
            "which may be misrecognitions of “steak” but are not included in the "
            "exact hotword counts.",
            "- A hotword alone is not decisive. “Steak” in a five-word team "
            "utterance is contextually strong, while an isolated word amid "
            "repeated generic text is weaker.",
            "- Long coherent off-topic transcripts probably reflect real audible "
            "speech or media, but not necessarily the participant or the game. "
            "This is especially important for `vb4B-qdXV`, `Myty_SCuO`, and "
            "`99TH51Ssj`.",
            "",
            "## Appendix",
            "",
            "- [`whisper_only_room_player_hotwords.csv`](whisper_only_room_player_hotwords.csv) "
            "contains all 36 eligible player tracks, complete Whisper task text, "
            "hotword counts, metadata, and manual ratings.",
            "- The analysis is reproducible with "
            "[`scripts/analyze_whisper_only_gameplay_evidence.py`](../../scripts/analyze_whisper_only_gameplay_evidence.py).",
            "",
        ]
    )

    write_csv(csv_path, output_rows)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"Whisper-only gameplay analysis complete: rooms={len(target_rooms)}, "
        f"players={len(output_rows)}, detected={len(detected_rows)}"
    )
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
