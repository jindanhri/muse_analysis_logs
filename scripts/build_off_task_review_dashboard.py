#!/usr/bin/env python3
"""Build a local dashboard for reviewing grouped off-task transcript candidates.

The dashboard is a single dependency-free HTML file.  It does not modify the
input decisions CSV: edits are autosaved in browser local storage and can be
exported back to the exact five-column group-decisions schema.

Usage::

    python scripts/build_off_task_review_dashboard.py \
      GROUPS_CSV GROUP_DECISIONS_CSV AUDIO_INDEX_CSV OUTPUT_HTML [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import quote


PLANNED_GROUP_FIELDS = (
    "review_group_id",
    "category",
    "confidence",
    "recommendation",
    "study_room_id",
    "publisher_identity",
    "transcript_relative_path",
    "segment_selector",
    "selected_segment_count",
    "first_source_csv_line",
    "last_source_csv_line",
    "first_absolute_start_utc",
    "last_absolute_end_utc",
    "task_grids",
    "review_unit",
    "rationale",
    "representative_source_csv_line",
    "representative_segment_index",
    "representative_text",
    "representative_avg_logprob",
)
REAL_GROUP_FIELDS = (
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
)
DECISION_TRAILING_FIELDS = (
    "decision",
    "decision_reason",
    "decided_by",
    "decided_at_utc",
)
PLANNED_DECISION_FIELDS = (
    "review_group_id",
    *DECISION_TRAILING_FIELDS,
)
REAL_DECISION_FIELDS = (
    "group_id",
    *DECISION_TRAILING_FIELDS,
)
# Backwards-compatible names for callers/tests written for the planned schema.
GROUP_FIELDS = PLANNED_GROUP_FIELDS
DECISION_FIELDS = PLANNED_DECISION_FIELDS
AUDIO_FIELDS = (
    "review_group_id",
    "clip_label",
    "output_path",
    "start",
    "end",
)
AUDIO_REQUIRED_FIELDS = (
    "review_group_id",
    "clip_label",
    "start",
    "end",
)
ALLOWED_DECISIONS = frozenset({"", "pending", "keep", "remove", "defer"})


class DashboardError(ValueError):
    """Raised when input validation or safe output generation fails."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class DashboardSummary:
    group_count: int
    selected_segment_count: int
    audio_clip_count: int
    missing_audio_count: int
    output_path: Path


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a dependency-free local HTML dashboard for reviewing "
            "grouped off-task transcript candidates."
        )
    )
    parser.add_argument("groups_csv", type=Path)
    parser.add_argument("group_decisions_csv", type=Path)
    parser.add_argument("audio_index_csv", type=Path)
    parser.add_argument("output_html", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace OUTPUT_HTML if it already exists",
    )
    return parser.parse_args(argv)


def read_csv_document(path: Path, label: str) -> CsvDocument:
    if not path.is_file():
        raise DashboardError(f"{label} CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                header = tuple(next(reader))
            except StopIteration as exc:
                raise DashboardError(f"{label} CSV is empty: {path}") from exc
            if not header or any(not field for field in header):
                raise DashboardError(f"{label} CSV has an empty column name: {path}")
            duplicates = sorted({field for field in header if header.count(field) > 1})
            if duplicates:
                raise DashboardError(
                    f"{label} CSV has duplicate columns: " + ", ".join(duplicates)
                )

            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(header):
                    raise DashboardError(
                        f"{label} CSV line {line_number} has {len(values)} values; "
                        f"expected {len(header)}."
                    )
                rows.append(dict(zip(header, values)))
    except UnicodeError as exc:
        raise DashboardError(f"{label} CSV is not valid UTF-8: {path}: {exc}") from exc
    except csv.Error as exc:
        raise DashboardError(f"Could not parse {label} CSV {path}: {exc}") from exc
    except OSError as exc:
        raise DashboardError(f"Could not read {label} CSV {path}: {exc}") from exc
    return CsvDocument(path=path, fieldnames=header, rows=tuple(rows))


def require_fields(document: CsvDocument, fields: Sequence[str], label: str) -> None:
    missing = [field for field in fields if field not in document.fieldnames]
    if missing:
        raise DashboardError(
            f"{label} CSV is missing required columns: " + ", ".join(missing)
        )


def detect_group_schema(document: CsvDocument) -> tuple[tuple[str, ...], str]:
    """Return the supported group schema and its source ID column."""
    available = set(document.fieldnames)
    planned_missing = [field for field in PLANNED_GROUP_FIELDS if field not in available]
    real_missing = [field for field in REAL_GROUP_FIELDS if field not in available]
    if not planned_missing:
        return PLANNED_GROUP_FIELDS, "review_group_id"
    if not real_missing:
        return REAL_GROUP_FIELDS, "group_id"
    raise DashboardError(
        "Groups CSV is missing required columns for both supported schemas; "
        "planned schema missing: "
        + ", ".join(planned_missing)
        + "; detector schema missing: "
        + ", ".join(real_missing)
    )


def detect_decision_id_column(document: CsvDocument) -> str:
    if document.fieldnames == PLANNED_DECISION_FIELDS:
        return "review_group_id"
    if document.fieldnames == REAL_DECISION_FIELDS:
        return "group_id"
    raise DashboardError(
        "Group decisions CSV columns must exactly match, in order, either: "
        + ", ".join(PLANNED_DECISION_FIELDS)
        + "; or: "
        + ", ".join(REAL_DECISION_FIELDS)
    )


def representative_text_for_display(value: str) -> str:
    """Turn the detector's JSON representative list into readable plain text."""
    if not value:
        return ""
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return value
    if not isinstance(parsed, list):
        return value
    lines: list[str] = []
    for entry in parsed:
        if isinstance(entry, dict) and "text" in entry:
            index = entry.get("segment_index")
            prefix = f"Segment {index}: " if index not in (None, "") else ""
            lines.append(prefix + str(entry["text"]))
        elif isinstance(entry, str):
            lines.append(entry)
        else:
            return value
    return "\n".join(lines) if lines else value


def normalized_group_row(
    original: dict[str, str], *, source_id_column: str, line_number: int
) -> tuple[str, dict[str, str]]:
    """Add one canonical UI vocabulary without discarding source columns."""
    row = dict(original)
    group_id = row[source_id_column].strip()
    if not group_id:
        raise DashboardError(
            f"Groups CSV line {line_number} has a blank {source_id_column}."
        )
    row["review_group_id"] = group_id
    row["selected_segment_count"] = str(
        parse_positive_count(row["selected_segment_count"], line_number=line_number)
    )

    if source_id_column == "group_id":
        row["segment_selector"] = row["selector_expression"]
        row["first_absolute_start_utc"] = row["absolute_start_utc_min"]
        row["last_absolute_end_utc"] = row["absolute_end_utc_max"]
        row["representative_text"] = representative_text_for_display(
            row["representative_texts"]
        )
        row.setdefault("review_unit", "")
        row.setdefault("representative_source_csv_line", "")
        row.setdefault("representative_segment_index", "")
        row.setdefault("representative_avg_logprob", "")
    else:
        first_line = row.get("first_source_csv_line", "")
        last_line = row.get("last_source_csv_line", "")
        if first_line and last_line and first_line != last_line:
            row["source_csv_line_ranges"] = f"{first_line}-{last_line}"
        else:
            row["source_csv_line_ranges"] = first_line or last_line
        row.setdefault("selected_segment_index_ranges", "")
        row.setdefault("task_assets", "")
        row.setdefault("study_ids", "")
    return group_id, row


def parse_positive_count(value: str, *, line_number: int) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise DashboardError(
            f"Groups CSV line {line_number} has invalid selected_segment_count "
            f"{value!r}; expected a positive integer."
        ) from exc
    if parsed <= 0 or str(parsed) != value.strip():
        raise DashboardError(
            f"Groups CSV line {line_number} has invalid selected_segment_count "
            f"{value!r}; expected a positive integer."
        )
    return parsed


def normalize_decision(value: str, *, line_number: int) -> str:
    normalized = value.strip().lower()
    if normalized not in ALLOWED_DECISIONS:
        raise DashboardError(
            f"Group decisions CSV line {line_number} has unsupported decision "
            f"{value!r}; expected blank, pending, keep, remove, or defer."
        )
    return normalized


def validate_inputs(
    groups: CsvDocument, decisions: CsvDocument, audio_index: CsvDocument
) -> tuple[
    dict[str, dict[str, str]],
    dict[str, dict[str, str]],
    dict[str, tuple[dict[str, Any], ...]],
    str,
    str,
]:
    _, group_id_column = detect_group_schema(groups)
    decision_id_column = detect_decision_id_column(decisions)
    # ``output_path`` is present in a sliced-audio index but absent from the
    # detector's pre-slicing manifest.  The latter is still useful: every clip
    # is shown as missing until the WAV index is supplied.
    require_fields(audio_index, AUDIO_REQUIRED_FIELDS, "Audio index")
    if not groups.rows:
        raise DashboardError("Groups CSV has no data rows.")

    groups_by_id: dict[str, dict[str, str]] = {}
    for line_number, original in enumerate(groups.rows, start=2):
        group_id, row = normalized_group_row(
            original, source_id_column=group_id_column, line_number=line_number
        )
        if group_id in groups_by_id:
            raise DashboardError(
                f"Groups CSV has duplicate {group_id_column} {group_id!r}."
            )
        groups_by_id[group_id] = row

    decisions_by_id: dict[str, dict[str, str]] = {}
    for line_number, original in enumerate(decisions.rows, start=2):
        row = dict(original)
        group_id = row[decision_id_column].strip()
        if not group_id:
            raise DashboardError(
                f"Group decisions CSV line {line_number} has a blank "
                f"{decision_id_column}."
            )
        if group_id in decisions_by_id:
            raise DashboardError(
                f"Group decisions CSV has duplicate {decision_id_column} "
                f"{group_id!r}."
            )
        row[decision_id_column] = group_id
        row["decision"] = normalize_decision(
            row["decision"], line_number=line_number
        )
        decisions_by_id[group_id] = row

    group_ids = set(groups_by_id)
    decision_ids = set(decisions_by_id)
    missing = sorted(group_ids - decision_ids)
    stale = sorted(decision_ids - group_ids)
    if missing or stale:
        details: list[str] = []
        if missing:
            details.append(
                f"missing {len(missing)} group ID(s): " + ", ".join(missing[:5])
            )
        if stale:
            details.append(
                f"contains {len(stale)} stale group ID(s): " + ", ".join(stale[:5])
            )
        raise DashboardError(
            "Group decisions CSV must contain exactly one row for every group; "
            + "; ".join(details)
        )

    audio_by_group: dict[str, list[dict[str, Any]]] = {group_id: [] for group_id in group_ids}
    labels: dict[tuple[str, str], int] = {}
    index_directory = audio_index.path.parent.resolve()
    for line_number, original in enumerate(audio_index.rows, start=2):
        row: dict[str, Any] = dict(original)
        group_id = str(row["review_group_id"]).strip()
        if not group_id:
            raise DashboardError(
                f"Audio index CSV line {line_number} has a blank review_group_id."
            )
        if group_id not in groups_by_id:
            raise DashboardError(
                f"Audio index CSV line {line_number} references stale or unknown "
                f"review_group_id {group_id!r}."
            )
        clip_label = str(row["clip_label"]).strip()
        if not clip_label:
            raise DashboardError(f"Audio index CSV line {line_number} has a blank clip_label.")
        label_key = (group_id, clip_label)
        if label_key in labels:
            raise DashboardError(
                f"Audio index CSV repeats clip_label {clip_label!r} for group "
                f"{group_id!r} at lines {labels[label_key]} and {line_number}."
            )
        labels[label_key] = line_number

        for timing_field in ("start", "end"):
            timing = str(row[timing_field]).strip()
            if timing:
                try:
                    number = float(timing)
                except ValueError as exc:
                    raise DashboardError(
                        f"Audio index CSV line {line_number} has invalid {timing_field} "
                        f"{timing!r}."
                    ) from exc
                if not math.isfinite(number):
                    raise DashboardError(
                        f"Audio index CSV line {line_number} has non-finite "
                        f"{timing_field} {timing!r}."
                    )

        raw_path = str(row.get("output_path", "")).strip()
        resolved_path: Path | None
        if not raw_path:
            resolved_path = None
        else:
            supplied = Path(raw_path)
            candidates = (
                (supplied.resolve(),)
                if supplied.is_absolute()
                else (
                    (index_directory / supplied).resolve(),
                    (Path.cwd() / supplied).resolve(),
                )
            )
            resolved_path = next((path for path in candidates if path.is_file()), candidates[0])
        row["review_group_id"] = group_id
        row["clip_label"] = clip_label
        row["_resolved_path"] = resolved_path
        audio_by_group[group_id].append(row)

    return (
        groups_by_id,
        decisions_by_id,
        {group_id: tuple(rows) for group_id, rows in audio_by_group.items()},
        group_id_column,
        decision_id_column,
    )


def relative_audio_url(path: Path, output_html: Path) -> str:
    relative = os.path.relpath(path, start=output_html.parent.resolve())
    return quote(Path(relative).as_posix(), safe="/._-~")


def build_dashboard_data(
    groups: CsvDocument,
    decisions: CsvDocument,
    groups_by_id: dict[str, dict[str, str]],
    decisions_by_id: dict[str, dict[str, str]],
    audio_by_group: dict[str, tuple[dict[str, Any], ...]],
    decision_id_column: str,
    output_html: Path,
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    clip_count = 0
    missing_count = 0
    selected_segment_count = 0
    for group_id, normalized_group in groups_by_id.items():
        group = dict(normalized_group)
        count = int(group["selected_segment_count"])
        selected_segment_count += count
        clips: list[dict[str, Any]] = []
        for indexed in audio_by_group[group_id]:
            clip_count += 1
            path = indexed["_resolved_path"]
            exists = path is not None and path.is_file()
            if not exists:
                missing_count += 1
            public = {key: value for key, value in indexed.items() if key != "_resolved_path"}
            public.update(
                {
                    "url": relative_audio_url(path, output_html) if path is not None else "",
                    "missing": not exists,
                    "missing_reason": (
                        ""
                        if exists
                        else (
                            "No output_path was supplied for this clip."
                            if path is None
                            else "The indexed audio file is missing from disk."
                        )
                    ),
                }
            )
            clips.append(public)
        items.append(
            {
                "group": group,
                "decision": dict(decisions_by_id[group_id]),
                "audio": clips,
            }
        )

    fingerprint_payload = {
        "group_columns": groups.fieldnames,
        "groups": [dict(row) for row in groups.rows],
        # A regenerated dashboard must not restore a browser autosave created
        # for an older input decision ledger with the same review groups.
        "decision_columns": decisions.fieldnames,
        "decisions": [
            dict(decisions_by_id[group_id]) for group_id in groups_by_id
        ],
    }
    fingerprint_json = json.dumps(
        fingerprint_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    fingerprint = hashlib.sha256(fingerprint_json.encode("utf-8")).hexdigest()[:24]
    return {
        "version": 1,
        "dataset_fingerprint": fingerprint,
        "decision_columns": list(decisions.fieldnames),
        "decision_id_column": decision_id_column,
        "allowed_decisions": sorted(ALLOWED_DECISIONS),
        "items": items,
        "summary": {
            "groups": len(items),
            "selected_segments": selected_segment_count,
            "audio_clips": clip_count,
            "missing_audio_clips": missing_count,
            "groups_without_audio": sum(not item["audio"] for item in items),
        },
    }


def json_for_html(value: Any) -> str:
    """Serialize JSON safely inside an HTML script element."""
    serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return (
        serialized.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Off-task transcript group review</title>
  <style>
    :root { color-scheme:light; --ink:#17202a; --muted:#596579; --line:#d4dce7; --paper:#fff; --wash:#f4f7fa; --blue:#155eef; --green:#067647; --red:#b42318; --amber:#b54708; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--wash); color:var(--ink); font:15px/1.45 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
    header { position:sticky; top:0; z-index:10; background:rgba(255,255,255,.97); border-bottom:1px solid var(--line); padding:1rem max(1rem,calc((100vw - 1200px)/2)); }
    main { max-width:1200px; margin:0 auto; padding:1rem; }
    h1 { margin:0 0 .25rem; font-size:1.45rem; } h2 { margin:.35rem 0; font-size:1.2rem; overflow-wrap:anywhere; } p { margin:.35rem 0; }
    .muted { color:var(--muted); } .warning { color:var(--red); font-weight:700; }
    .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(125px,1fr)); gap:.55rem; margin:.75rem 0; }
    .stat { background:var(--wash); border:1px solid var(--line); border-radius:.55rem; padding:.5rem .65rem; } .stat strong { display:block; font-size:1.2rem; }
    progress { width:100%; height:.8rem; }
    .filters { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:.65rem; margin:.8rem 0; }
    label { display:flex; flex-direction:column; gap:.2rem; font-weight:650; } input,select,textarea,button { font:inherit; }
    input,select,textarea { width:100%; border:1px solid #aab6c4; border-radius:.35rem; padding:.45rem; background:#fff; color:var(--ink); } textarea { min-height:3.8rem; resize:vertical; }
    button,.file-button { border:1px solid #98a6b6; border-radius:.4rem; background:#fff; padding:.48rem .7rem; cursor:pointer; font-weight:650; } button:hover,.file-button:hover { background:#edf3ff; }
    button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible,audio:focus-visible { outline:3px solid #84adff; outline-offset:2px; }
    .actions,.badges,.decision-buttons { display:flex; flex-wrap:wrap; gap:.45rem; align-items:center; } .file-button input { position:absolute; width:1px; height:1px; opacity:0; }
    #status { min-height:1.5rem; margin:.45rem 0; font-weight:650; }
    .card { background:var(--paper); border:1px solid var(--line); border-left:5px solid #98a2b3; border-radius:.65rem; margin:1rem 0; padding:1rem; box-shadow:0 1px 3px rgba(16,24,40,.06); }
    .card[data-decision="keep"] { border-left-color:var(--green); } .card[data-decision="remove"] { border-left-color:var(--red); } .card[data-decision="defer"] { border-left-color:var(--amber); }
    .badge { display:inline-block; background:#eef2f6; border-radius:999px; padding:.17rem .5rem; font-size:.83rem; } .badge.missing { color:var(--red); background:#fef3f2; font-weight:700; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:.8rem 1rem; } .panel { background:var(--wash); border-radius:.45rem; padding:.55rem .7rem; overflow-wrap:anywhere; }
    .representative { white-space:pre-wrap; font-size:1.06rem; } .semantics { border-left:4px solid var(--amber); padding:.5rem .7rem; background:#fffaeb; margin:.7rem 0; }
    .audio-list { display:grid; gap:.6rem; margin:.7rem 0; } .audio-clip { border:1px solid var(--line); border-radius:.45rem; padding:.65rem; background:#fafcff; } audio { display:block; width:100%; margin:.35rem 0; }
    fieldset { border:0; padding:0; margin:.8rem 0 0; } legend { font-weight:700; margin-bottom:.35rem; }
    .decision-buttons button[aria-pressed="true"] { color:#fff; border-color:transparent; background:var(--blue); } .decision-buttons button[data-value="keep"][aria-pressed="true"] { background:var(--green); } .decision-buttons button[data-value="remove"][aria-pressed="true"] { background:var(--red); } .decision-buttons button[data-value="defer"][aria-pressed="true"] { background:var(--amber); }
    code { font-size:.88em; overflow-wrap:anywhere; } .empty { padding:2rem; text-align:center; color:var(--muted); }
    @media (max-width:620px) { header { position:static; } main { padding:.6rem; } .card { padding:.75rem; } }
  </style>
</head>
<body>
<header>
  <h1>Off-task transcript group review</h1>
  <p class="muted">Each decision applies to every selected transcript segment in that group. Recommendations are never applied on page load.</p>
  <div class="stats" aria-label="Review progress">
    <div class="stat"><strong id="total-groups">0</strong>Candidate groups</div>
    <div class="stat"><strong id="total-segments">0</strong>Candidate segments</div>
    <div class="stat"><strong id="reviewed-groups">0</strong>Reviewed groups</div>
    <div class="stat"><strong id="keep-groups">0</strong>Keep groups</div>
    <div class="stat"><strong id="remove-groups">0</strong>Remove groups</div>
    <div class="stat"><strong id="remove-segments">0</strong>Segments marked remove</div>
    <div class="stat"><strong id="defer-groups">0</strong>Deferred groups</div>
    <div class="stat"><strong id="pending-groups">0</strong>Pending / unset</div>
  </div>
  <progress id="progress" value="0" max="1" aria-label="Group review completion"></progress>
</header>
<main>
  <section aria-labelledby="filters-heading">
    <h2 id="filters-heading">Filter and decide</h2>
    <div class="filters">
      <label>Category<select id="category-filter"><option value="">All</option></select></label>
      <label>Confidence<select id="confidence-filter"><option value="">All</option></select></label>
      <label>Recommendation<select id="recommendation-filter"><option value="">All</option></select></label>
      <label>Decision<select id="decision-filter"><option value="">All</option><option value="__unset__">Unset</option><option value="pending">Pending</option><option value="keep">Keep</option><option value="remove">Remove</option><option value="defer">Defer</option></select></label>
      <label>Room<select id="room-filter"><option value="">All</option></select></label>
      <label>Search text<input id="text-filter" type="search" placeholder="Text, rationale, speaker, group…" aria-label="Search review groups"></label>
    </div>
    <div class="actions">
      <button id="bulk-recommendations" type="button">Accept keep/remove recommendations for filtered pending groups</button>
      <label class="file-button">Import group decisions CSV<input id="import-file" type="file" accept=".csv,text/csv" aria-label="Import group decisions CSV"></label>
      <button id="export-decisions" type="button">Export group decisions CSV</button>
      <button id="reset-input" type="button">Reset to input decisions</button>
    </div>
    <p id="visible-summary" class="muted"></p><div id="status" role="status" aria-live="polite"></div>
  </section>
  <section id="cards" aria-label="Off-task transcript review groups"></section>
</main>

<template id="card-template">
  <article class="card">
    <div class="badges"><span class="badge group-id"></span><span class="badge category"></span><span class="badge confidence"></span><span class="badge recommendation"></span><span class="badge decision"></span><span class="badge segment-count"></span><span class="badge audio-status"></span></div>
    <h2 class="representative"></h2>
    <p class="metadata muted"></p>
    <div class="semantics"></div>
    <div class="grid">
      <div class="panel"><strong>Why this was flagged</strong><p class="rationale"></p></div>
      <div class="panel"><strong>Selection</strong><p class="selection"></p></div>
      <div class="panel"><strong>Time range</strong><p class="time-range"></p></div>
      <div class="panel"><strong>Provenance</strong><p class="provenance"></p></div>
    </div>
    <div class="audio-list" aria-label="Representative audio clips"></div>
    <div class="grid">
      <label>Decision reason<textarea class="decision-reason"></textarea></label>
      <label>Reviewer<input class="reviewer" type="text"></label>
    </div>
    <fieldset><legend>Decision for the complete group</legend><div class="decision-buttons"><button type="button" data-value="keep">Keep</button><button type="button" data-value="remove">Remove</button><button type="button" data-value="defer">Defer</button><button type="button" data-value="pending">Pending</button></div></fieldset>
  </article>
</template>

<script id="dashboard-data" type="application/json">__DASHBOARD_DATA__</script>
<script>
"use strict";
const dashboard=JSON.parse(document.getElementById("dashboard-data").textContent);
const items=dashboard.items, decisionColumns=dashboard.decision_columns.slice(), decisionIdColumn=dashboard.decision_id_column, allowedDecisions=new Set(dashboard.allowed_decisions);
const initialDecisions=new Map(items.map(item=>[item.group.review_group_id,{...item.decision}]));
const decisions=new Map(items.map(item=>[item.group.review_group_id,{...item.decision}]));
const storageKey="off-task-group-review:"+dashboard.dataset_fingerprint;
const byId=id=>document.getElementById(id), statusBox=byId("status");
const filters={category:byId("category-filter"),confidence:byId("confidence-filter"),recommendation:byId("recommendation-filter"),decision:byId("decision-filter"),room:byId("room-filter"),text:byId("text-filter")};

function setStatus(message,isError=false){statusBox.textContent=message;statusBox.style.color=isError?"var(--red)":"var(--green)";}
function normalizedDecision(value){const result=String(value||"").trim().toLowerCase();if(!allowedDecisions.has(result))throw new Error("Unsupported decision: "+value);return result;}
function orderedDecisionRows(){return items.map(item=>{const stored=decisions.get(item.group.review_group_id),row={};for(const column of decisionColumns)row[column]=stored[column]==null?"":String(stored[column]);return row;});}
function autosave(){try{localStorage.setItem(storageKey,JSON.stringify({fingerprint:dashboard.dataset_fingerprint,rows:orderedDecisionRows()}));}catch(error){setStatus("Could not autosave in this browser: "+error.message,true);}}
function loadLocalState(){try{const raw=localStorage.getItem(storageKey);if(!raw)return;const saved=JSON.parse(raw),expected=new Set(items.map(item=>item.group.review_group_id));if(!saved||saved.fingerprint!==dashboard.dataset_fingerprint||!Array.isArray(saved.rows)||saved.rows.length!==expected.size)return;const loaded=new Map();for(const row of saved.rows){const id=row&&row[decisionIdColumn];if(!row||!expected.has(id)||loaded.has(id))return;row.decision=normalizedDecision(row.decision);loaded.set(id,row);}for(const [id,row]of loaded)decisions.set(id,{...decisions.get(id),...row});setStatus("Restored autosaved group decisions from this browser.");}catch(error){setStatus("Could not restore browser autosave: "+error.message,true);}}
function addOptions(select,values){for(const value of [...new Set(values)].sort((a,b)=>a.localeCompare(b))){const option=document.createElement("option");option.value=value;option.textContent=value||"(blank)";select.appendChild(option);}}
addOptions(filters.category,items.map(item=>item.group.category));addOptions(filters.confidence,items.map(item=>item.group.confidence));addOptions(filters.recommendation,items.map(item=>item.group.recommendation));addOptions(filters.room,items.map(item=>item.group.study_room_id));

function itemMatches(item){const g=item.group,d=normalizedDecision(decisions.get(g.review_group_id).decision);if(filters.category.value&&g.category!==filters.category.value)return false;if(filters.confidence.value&&g.confidence!==filters.confidence.value)return false;if(filters.recommendation.value&&g.recommendation!==filters.recommendation.value)return false;if(filters.decision.value==="__unset__"&&d!=="")return false;if(filters.decision.value&&filters.decision.value!=="__unset__"&&d!==filters.decision.value)return false;if(filters.room.value&&g.study_room_id!==filters.room.value)return false;const needle=filters.text.value.trim().toLocaleLowerCase();if(needle){const clips=item.audio.map(clip=>[clip.clip_label,clip.representative_text||""].join(" ")).join(" "),haystack=[...Object.values(g),clips].join(" ").toLocaleLowerCase();if(!haystack.includes(needle))return false;}return true;}
function updateCounts(){const counts={keep:0,remove:0,defer:0,pending:0,unset:0},removedSegments={value:0};for(const item of items){const value=normalizedDecision(decisions.get(item.group.review_group_id).decision);if(value==="")counts.unset++;else counts[value]++;if(value==="remove")removedSegments.value+=Number(item.group.selected_segment_count);}const reviewed=counts.keep+counts.remove+counts.defer;byId("total-groups").textContent=items.length;byId("total-segments").textContent=dashboard.summary.selected_segments;byId("reviewed-groups").textContent=reviewed;byId("keep-groups").textContent=counts.keep;byId("remove-groups").textContent=counts.remove;byId("remove-segments").textContent=removedSegments.value;byId("defer-groups").textContent=counts.defer;byId("pending-groups").textContent=counts.pending+counts.unset;const progress=byId("progress");progress.max=items.length||1;progress.value=reviewed;}
function textOrDash(value){return value===undefined||value===null||value===""?"—":String(value);}
function setDecision(groupId,value){const row=decisions.get(groupId);row.decision=normalizedDecision(value);row.decided_at_utc=new Date().toISOString();autosave();render();}
function renderAudio(clip,groupId){const box=document.createElement("div");box.className="audio-clip";const heading=document.createElement("strong");heading.textContent=clip.clip_label;box.appendChild(heading);const detail=document.createElement("p");detail.className="muted";detail.textContent=`Recording-relative ${textOrDash(clip.start)}–${textOrDash(clip.end)} seconds${clip.representative_text?" · "+clip.representative_text:""}`;box.appendChild(detail);if(clip.missing){const warning=document.createElement("p");warning.className="warning";warning.setAttribute("role","alert");warning.textContent=clip.missing_reason;box.appendChild(warning);}else{const audio=document.createElement("audio");audio.controls=true;audio.preload="metadata";audio.src=clip.url;audio.setAttribute("aria-label",`Audio ${clip.clip_label} for group ${groupId}`);box.appendChild(audio);}return box;}
function renderCard(item){const g=item.group,d=decisions.get(g.review_group_id),decision=normalizedDecision(d.decision),count=Number(g.selected_segment_count),node=byId("card-template").content.firstElementChild.cloneNode(true);node.dataset.decision=decision;node.dataset.reviewGroupId=g.review_group_id;node.querySelector(".group-id").textContent="Group "+g.review_group_id;node.querySelector(".category").textContent="Category: "+textOrDash(g.category);node.querySelector(".confidence").textContent="Confidence: "+textOrDash(g.confidence);node.querySelector(".recommendation").textContent="Recommendation: "+textOrDash(g.recommendation);node.querySelector(".decision").textContent="Decision: "+(decision||"unset");node.querySelector(".segment-count").textContent=count+" selected segment"+(count===1?"":"s");const missing=item.audio.filter(clip=>clip.missing).length,audioStatus=node.querySelector(".audio-status");audioStatus.textContent=item.audio.length?`${item.audio.length} audio clip(s)${missing?`, ${missing} missing`:""}`:"No audio clips";if(missing||!item.audio.length)audioStatus.classList.add("missing");node.querySelector(".representative").textContent=textOrDash(g.representative_text);node.querySelector(".metadata").textContent=`Room ${textOrDash(g.study_room_id)} · speaker ${textOrDash(g.publisher_identity)} · grids ${textOrDash(g.task_grids)} · task assets ${textOrDash(g.task_assets)} · review unit ${textOrDash(g.review_unit)}`;node.querySelector(".semantics").textContent=`Keep preserves all ${count} selected segment${count===1?"":"s"}. Remove excludes all ${count} from the eventual cleaned transcript; it does not remove unrelated segments between them.`;node.querySelector(".rationale").textContent=textOrDash(g.rationale);const indexRanges=g.selected_segment_index_ranges?` · selected index ranges ${g.selected_segment_index_ranges}`:"",representative=g.representative_segment_index?` · representative segment ${g.representative_segment_index} (avg_logprob ${textOrDash(g.representative_avg_logprob)})`:"";node.querySelector(".selection").textContent=`Selector ${textOrDash(g.segment_selector)}${indexRanges}${representative}`;
node.querySelector(".time-range").textContent=`${textOrDash(g.first_absolute_start_utc)} through ${textOrDash(g.last_absolute_end_utc)}`;node.querySelector(".provenance").textContent=`${textOrDash(g.transcript_relative_path)} · source CSV lines ${textOrDash(g.source_csv_line_ranges)} · study ${textOrDash(g.study_ids)}`;const audioList=node.querySelector(".audio-list");if(item.audio.length){for(const clip of item.audio)audioList.appendChild(renderAudio(clip,g.review_group_id));}else{const note=document.createElement("p");note.className="warning";note.textContent="No representative audio clip is indexed for this group.";audioList.appendChild(note);}const reason=node.querySelector(".decision-reason");reason.value=d.decision_reason||"";reason.setAttribute("aria-label","Decision reason for group "+g.review_group_id);reason.addEventListener("input",()=>{d.decision_reason=reason.value;autosave();});const reviewer=node.querySelector(".reviewer");reviewer.value=d.decided_by||"";reviewer.setAttribute("aria-label","Reviewer for group "+g.review_group_id);reviewer.addEventListener("input",()=>{d.decided_by=reviewer.value;autosave();});for(const button of node.querySelectorAll(".decision-buttons button")){button.setAttribute("aria-pressed",button.dataset.value===decision?"true":"false");button.setAttribute("aria-label",`${button.textContent} complete group ${g.review_group_id} (${count} segments)`);button.addEventListener("click",()=>setDecision(g.review_group_id,button.dataset.value));}return node;}
function render(){updateCounts();const visible=items.filter(itemMatches),container=byId("cards"),visibleSegments=visible.reduce((total,item)=>total+Number(item.group.selected_segment_count),0);container.replaceChildren();byId("visible-summary").textContent=`Showing ${visible.length} of ${items.length} groups (${visibleSegments} selected segments). ${dashboard.summary.missing_audio_clips} indexed audio clip(s) are missing and ${dashboard.summary.groups_without_audio} group(s) have no indexed clip.`;if(!visible.length){const empty=document.createElement("p");empty.className="empty";empty.textContent="No review groups match these filters.";container.appendChild(empty);return;}const fragment=document.createDocumentFragment();for(const item of visible)fragment.appendChild(renderCard(item));container.appendChild(fragment);}
for(const control of Object.values(filters))control.addEventListener("input",render);

byId("bulk-recommendations").addEventListener("click",()=>{const candidates=items.filter(itemMatches).filter(item=>{const value=normalizedDecision(decisions.get(item.group.review_group_id).decision);return(value===""||value==="pending")&&(item.group.recommendation==="keep"||item.group.recommendation==="remove");});if(!candidates.length){setStatus("No filtered pending groups have keep/remove recommendations.");return;}const segments=candidates.reduce((total,item)=>total+Number(item.group.selected_segment_count),0);if(!window.confirm(`Apply keep/remove recommendations to ${candidates.length} filtered group(s), covering ${segments} selected segment(s)? A remove decision applies to every selected segment in its group.`))return;const now=new Date().toISOString();for(const item of candidates){const row=decisions.get(item.group.review_group_id);row.decision=item.group.recommendation;row.decided_at_utc=now;}autosave();setStatus(`Applied ${candidates.length} group recommendations. Export the decisions CSV to save them outside this browser.`);render();});
function csvCell(value){const text=value==null?"":String(value);return/[",\r\n]/.test(text)?'"'+text.replaceAll('"','""')+'"':text;}
function decisionsCsv(){const lines=[decisionColumns.map(csvCell).join(",")];for(const row of orderedDecisionRows())lines.push(decisionColumns.map(column=>csvCell(row[column])).join(","));return lines.join("\r\n")+"\r\n";}
byId("export-decisions").addEventListener("click",()=>{const blob=new Blob([decisionsCsv()],{type:"text/csv;charset=utf-8"}),url=URL.createObjectURL(blob),link=document.createElement("a");link.href=url;link.download="off_task_review_group_decisions.csv";document.body.appendChild(link);link.click();link.remove();URL.revokeObjectURL(url);setStatus("Exported the exact group decisions CSV schema.");});
function parseCsv(text){if(text.charCodeAt(0)===0xFEFF)text=text.slice(1);const rows=[];let row=[],field="",quoted=false;for(let i=0;i<text.length;i++){const char=text[i];if(quoted){if(char==='"'&&text[i+1]==='"'){field+='"';i++;}else if(char==='"')quoted=false;else field+=char;}else if(char==='"'&&field==="")quoted=true;else if(char===","){row.push(field);field="";}else if(char==="\n"||char==="\r"){if(char==="\r"&&text[i+1]==="\n")i++;row.push(field);rows.push(row);row=[];field="";}else field+=char;}if(quoted)throw new Error("CSV ends inside a quoted field.");if(field!==""||row.length){row.push(field);rows.push(row);}return rows;}
function importDecisionText(text){const parsed=parseCsv(text);if(!parsed.length)throw new Error("CSV is empty.");if(JSON.stringify(parsed[0])!==JSON.stringify(decisionColumns))throw new Error("CSV columns/order do not exactly match the group decisions schema.");if(parsed.length-1!==items.length)throw new Error(`Expected ${items.length} decision rows; found ${parsed.length-1}.`);const imported=new Map();for(let index=1;index<parsed.length;index++){const values=parsed[index];if(values.length!==decisionColumns.length)throw new Error(`CSV row ${index+1} has the wrong number of values.`);const row=Object.fromEntries(decisionColumns.map((column,columnIndex)=>[column,values[columnIndex]])),id=row[decisionIdColumn];if(imported.has(id))throw new Error(`Duplicate ${decisionIdColumn} in import: ${id}`);row.decision=normalizedDecision(row.decision);imported.set(id,row);}for(const item of items){const id=item.group.review_group_id;if(!imported.has(id))throw new Error(`Missing ${decisionIdColumn} in import: ${id}`);}for(const id of imported.keys())if(!decisions.has(id))throw new Error(`Unknown ${decisionIdColumn} in import: ${id}`);for(const [id,row]of imported)decisions.set(id,row);autosave();render();setStatus("Imported and validated group decisions CSV.");}
byId("import-file").addEventListener("change",async event=>{const file=event.target.files[0];if(!file)return;try{importDecisionText(await file.text());}catch(error){setStatus("Import failed: "+error.message,true);}event.target.value="";});
byId("reset-input").addEventListener("click",()=>{if(!window.confirm("Discard this browser's edits and restore the input group decisions CSV?"))return;for(const [id,row]of initialDecisions)decisions.set(id,{...row});localStorage.removeItem(storageKey);setStatus("Restored the decisions supplied when this dashboard was built.");render();});
loadLocalState();render();
</script>
</body>
</html>
'''


def render_html(data: dict[str, Any]) -> str:
    return HTML_TEMPLATE.replace("__DASHBOARD_DATA__", json_for_html(data))


def atomic_write_text(path: Path, content: str, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise DashboardError(f"Output already exists; use --overwrite to replace it: {path}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DashboardError(f"Could not create output directory {path.parent}: {exc}") from exc

    staged: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            staged = Path(output_file.name)
            output_file.write(content)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(staged, path)
    except OSError as exc:
        if staged is not None:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                pass
        raise DashboardError(f"Could not write dashboard {path}: {exc}") from exc


def build_dashboard(
    groups_csv: Path,
    group_decisions_csv: Path,
    audio_index_csv: Path,
    output_html: Path,
    *,
    overwrite: bool = False,
) -> DashboardSummary:
    if output_html.exists() and not overwrite:
        raise DashboardError(f"Output already exists; use --overwrite to replace it: {output_html}")
    groups = read_csv_document(groups_csv, "Groups")
    decisions = read_csv_document(group_decisions_csv, "Group decisions")
    audio_index = read_csv_document(audio_index_csv, "Audio index")
    (
        groups_by_id,
        decisions_by_id,
        audio_by_group,
        _,
        decision_id_column,
    ) = validate_inputs(groups, decisions, audio_index)
    data = build_dashboard_data(
        groups,
        decisions,
        groups_by_id,
        decisions_by_id,
        audio_by_group,
        decision_id_column,
        output_html.resolve(),
    )
    atomic_write_text(output_html, render_html(data), overwrite=overwrite)
    return DashboardSummary(
        group_count=data["summary"]["groups"],
        selected_segment_count=data["summary"]["selected_segments"],
        audio_clip_count=data["summary"]["audio_clips"],
        missing_audio_count=data["summary"]["missing_audio_clips"],
        output_path=output_html,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = build_dashboard(
            args.groups_csv,
            args.group_decisions_csv,
            args.audio_index_csv,
            args.output_html,
            overwrite=args.overwrite,
        )
    except DashboardError as exc:
        eprint(f"error: {exc}")
        return 1
    print(
        f"Wrote {summary.output_path} with {summary.group_count} review group(s), "
        f"{summary.selected_segment_count} selected segment(s), "
        f"{summary.audio_clip_count} audio clip(s), and "
        f"{summary.missing_audio_count} missing audio clip(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
