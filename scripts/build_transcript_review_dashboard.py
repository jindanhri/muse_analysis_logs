#!/usr/bin/env python3
"""Build a self-contained, local dashboard for transcript review.

The generated HTML never writes the decisions CSV itself.  Review edits are
autosaved in the browser's local storage and can be exported in the exact
column order of the supplied decisions CSV.

Usage::

    python scripts/build_transcript_review_dashboard.py \
      QUEUE_CSV DECISIONS_CSV AUDIO_ROOT OUTPUT_HTML [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import quote


REQUIRED_QUEUE_FIELDS = {
    "review_id",
    "recommended_action",
    "recommendation_reason",
    "study_room_id",
    "transcript_relative_path",
    "segment_index",
    "text",
    "avg_logprob",
    "blocking_issue_types",
    "advisory_issue_types",
    "previous_text",
    "next_text",
}
REQUIRED_DECISION_FIELDS = {
    "review_id",
    "transcript_relative_path",
    "segment_index",
    "decision",
    "decision_reason",
    "decided_by",
    "decided_at_utc",
}
QUEUE_KEY_FIELDS = ("transcript_relative_path", "segment_index")
ALLOWED_DECISIONS = frozenset({"", "pending", "keep", "remove", "defer"})
LOW_CONFIDENCE_BATCHES = ("001", "002", "003", "004")
PUNCTUATION_BATCH = "000"


class DashboardError(ValueError):
    """An input or output condition that makes dashboard generation unsafe."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class AudioMapping:
    review_id: str
    batch: str
    path: Path
    evidence: str
    grouped: bool


@dataclass(frozen=True)
class DashboardSummary:
    queue_count: int
    mapped_audio_count: int
    missing_audio_count: int
    output_path: Path


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a dependency-free local HTML dashboard for reviewing "
            "questionable transcript segments."
        )
    )
    parser.add_argument("queue_csv", type=Path)
    parser.add_argument("decisions_csv", type=Path)
    parser.add_argument("audio_root", type=Path)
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
            duplicate_fields = sorted(
                {field for field in header if header.count(field) > 1}
            )
            if duplicate_fields:
                raise DashboardError(
                    f"{label} CSV has duplicate columns: "
                    + ", ".join(duplicate_fields)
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
        raise DashboardError(
            f"{label} CSV is not valid UTF-8: {path}: {exc}"
        ) from exc
    except csv.Error as exc:
        raise DashboardError(f"Could not parse {label} CSV {path}: {exc}") from exc
    except OSError as exc:
        raise DashboardError(f"Could not read {label} CSV {path}: {exc}") from exc
    return CsvDocument(path=path, fieldnames=header, rows=tuple(rows))


def require_fields(document: CsvDocument, required: set[str], label: str) -> None:
    missing = sorted(required - set(document.fieldnames))
    if missing:
        raise DashboardError(
            f"{label} CSV is missing required columns: " + ", ".join(missing)
        )


def stable_key(row: dict[str, str], label: str, line_number: int) -> tuple[str, str]:
    values = tuple(row[field] for field in QUEUE_KEY_FIELDS)
    missing = [field for field, value in zip(QUEUE_KEY_FIELDS, values) if not value]
    if missing:
        raise DashboardError(
            f"{label} CSV line {line_number} has blank stable-key field(s): "
            + ", ".join(missing)
        )
    return values  # type: ignore[return-value]


def validate_inputs(
    queue: CsvDocument, decisions: CsvDocument
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    require_fields(queue, REQUIRED_QUEUE_FIELDS, "Review queue")
    require_fields(decisions, REQUIRED_DECISION_FIELDS, "Decisions")
    if not queue.rows:
        raise DashboardError("Review queue CSV has no data rows.")

    queue_by_id: dict[str, dict[str, str]] = {}
    queue_keys: dict[tuple[str, str], int] = {}
    for line_number, row in enumerate(queue.rows, start=2):
        review_id = row["review_id"]
        if not review_id:
            raise DashboardError(
                f"Review queue CSV line {line_number} has a blank review_id."
            )
        if review_id in queue_by_id:
            raise DashboardError(
                f"Review queue CSV has duplicate review_id {review_id!r}."
            )
        key = stable_key(row, "Review queue", line_number)
        if key in queue_keys:
            raise DashboardError(
                "Review queue CSV has duplicate transcript/segment key at lines "
                f"{queue_keys[key]} and {line_number}: {key!r}"
            )
        queue_by_id[review_id] = row
        queue_keys[key] = line_number

    decisions_by_id: dict[str, dict[str, str]] = {}
    decision_keys: dict[tuple[str, str], int] = {}
    for line_number, original_row in enumerate(decisions.rows, start=2):
        row = dict(original_row)
        review_id = row["review_id"]
        if not review_id:
            raise DashboardError(
                f"Decisions CSV line {line_number} has a blank review_id."
            )
        if review_id in decisions_by_id:
            raise DashboardError(f"Decisions CSV has duplicate review_id {review_id!r}.")
        key = stable_key(row, "Decisions", line_number)
        if key in decision_keys:
            raise DashboardError(
                "Decisions CSV has duplicate transcript/segment key at lines "
                f"{decision_keys[key]} and {line_number}: {key!r}"
            )
        normalized_decision = row["decision"].strip().lower()
        if normalized_decision not in ALLOWED_DECISIONS:
            raise DashboardError(
                f"Decisions CSV line {line_number} has unsupported decision "
                f"{row['decision']!r}; expected blank, pending, keep, remove, or defer."
            )
        row["decision"] = normalized_decision
        decisions_by_id[review_id] = row
        decision_keys[key] = line_number

    queue_ids = set(queue_by_id)
    decision_ids = set(decisions_by_id)
    missing_ids = sorted(queue_ids - decision_ids)
    extra_ids = sorted(decision_ids - queue_ids)
    if missing_ids or extra_ids:
        details: list[str] = []
        if missing_ids:
            details.append(
                f"missing {len(missing_ids)} queue review_id(s): "
                + ", ".join(missing_ids[:5])
            )
        if extra_ids:
            details.append(
                f"contains {len(extra_ids)} unknown review_id(s): "
                + ", ".join(extra_ids[:5])
            )
        raise DashboardError(
            "Decisions CSV must contain exactly one row for every queue row; "
            + "; ".join(details)
        )

    for review_id, queue_row in queue_by_id.items():
        decision_row = decisions_by_id[review_id]
        queue_key = tuple(queue_row[field] for field in QUEUE_KEY_FIELDS)
        decision_key = tuple(decision_row[field] for field in QUEUE_KEY_FIELDS)
        if queue_key != decision_key:
            raise DashboardError(
                f"Decisions row {review_id!r} does not match its queue "
                f"transcript/segment key: {decision_key!r} != {queue_key!r}"
            )
    return queue_by_id, decisions_by_id


def find_index_path(audio_root: Path, batch: str) -> Path | None:
    """Find one known batch index without recursively accepting stale copies."""
    directory_name = f"audio_batch_{batch}_clips"
    candidates = [
        audio_root / directory_name / "segments_index.csv",
        audio_root.parent / directory_name / "segments_index.csv",
    ]
    if audio_root.name == directory_name:
        candidates.insert(0, audio_root / "segments_index.csv")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def resolve_audio_path(raw_path: str, index_path: Path, audio_root: Path) -> Path:
    supplied = Path(raw_path)
    if supplied.is_absolute():
        return supplied.resolve()

    candidates: list[Path] = [
        Path.cwd() / supplied,
        audio_root / supplied,
        index_path.parent / supplied,
    ]
    marker = index_path.parent.name
    if marker in supplied.parts:
        marker_position = supplied.parts.index(marker)
        suffix = Path(*supplied.parts[marker_position:])
        candidates.extend((audio_root / suffix, index_path.parent.parent / suffix))
    candidates.append(index_path.parent / supplied.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    # Retain the most structurally meaningful candidate so the dashboard can
    # show where the missing WAV was expected.
    if marker in supplied.parts:
        return (index_path.parent.parent / suffix).resolve()
    return (audio_root / supplied).resolve()


def load_audio_mappings(audio_root: Path) -> dict[str, AudioMapping]:
    if not audio_root.is_dir():
        raise DashboardError(f"Audio root is not a directory: {audio_root}")
    mappings: dict[str, AudioMapping] = {}
    for batch in (PUNCTUATION_BATCH, *LOW_CONFIDENCE_BATCHES):
        index_path = find_index_path(audio_root, batch)
        if index_path is None:
            continue
        index = read_csv_document(index_path, f"Audio batch {batch} index")
        id_field = "review_ids" if batch == PUNCTUATION_BATCH else "review_id"
        required = {id_field, "output_path"}
        require_fields(index, required, f"Audio batch {batch} index")
        for line_number, row in enumerate(index.rows, start=2):
            output_path = row["output_path"]
            if not output_path:
                raise DashboardError(
                    f"Audio batch {batch} index line {line_number} has blank output_path."
                )
            if batch == PUNCTUATION_BATCH:
                review_ids = [value.strip() for value in row[id_field].split(";")]
            else:
                review_ids = [row[id_field].strip()]
            if not review_ids or any(not value for value in review_ids):
                raise DashboardError(
                    f"Audio batch {batch} index line {line_number} has a blank review ID."
                )
            if len(set(review_ids)) != len(review_ids):
                raise DashboardError(
                    f"Audio batch {batch} index line {line_number} repeats a review ID."
                )
            path = resolve_audio_path(output_path, index_path, audio_root)
            evidence = row.get("evidence", "")
            for review_id in review_ids:
                if review_id in mappings:
                    previous = mappings[review_id]
                    raise DashboardError(
                        f"Audio indexes map review_id {review_id!r} more than once "
                        f"(batches {previous.batch} and {batch})."
                    )
                mappings[review_id] = AudioMapping(
                    review_id=review_id,
                    batch=batch,
                    path=path,
                    evidence=evidence,
                    grouped=batch == PUNCTUATION_BATCH,
                )
    return mappings


def relative_audio_url(audio_path: Path, output_html: Path) -> str:
    relative = os.path.relpath(audio_path, start=output_html.parent.resolve())
    return quote(Path(relative).as_posix(), safe="/._-~")


def build_dashboard_data(
    queue: CsvDocument,
    decisions: CsvDocument,
    decisions_by_id: dict[str, dict[str, str]],
    audio_mappings: dict[str, AudioMapping],
    output_html: Path,
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    mapped_count = 0
    present_count = 0
    for queue_row in queue.rows:
        review_id = queue_row["review_id"]
        mapping = audio_mappings.get(review_id)
        if mapping is None:
            audio = {
                "batch": "missing",
                "url": "",
                "missing": True,
                "missing_reason": "No batch audio mapping was found for this review row.",
                "evidence": "",
                "grouped": False,
            }
        else:
            mapped_count += 1
            exists = mapping.path.is_file()
            if exists:
                present_count += 1
            audio = {
                "batch": mapping.batch,
                "url": relative_audio_url(mapping.path, output_html),
                "missing": not exists,
                "missing_reason": (
                    "" if exists else "The mapped WAV file is missing from disk."
                ),
                "evidence": mapping.evidence,
                "grouped": mapping.grouped,
            }
        items.append(
            {
                "queue": dict(queue_row),
                "decision": dict(decisions_by_id[review_id]),
                "audio": audio,
            }
        )

    # Include the supplied decision ledger as well as row identities.  A rebuilt
    # dashboard must not restore browser-local decisions saved against an older
    # input ledger (for example, a blank ledger that predates an imported human
    # review CSV).
    fingerprint_payload = [
        {
            # Cover every ordered queue value, not just the stable identity.
            # A regenerated queue can retain the same review IDs while its
            # transcript snapshot, context, ranking, or evidence changes.
            # In that case browser-local decisions from the earlier page must
            # not be restored into the new dashboard.
            "queue_values": [row.get(column, "") for column in queue.fieldnames],
            "decision_values": [
                decisions_by_id[row["review_id"]].get(column, "")
                for column in decisions.fieldnames
            ],
        }
        for row in queue.rows
    ]
    fingerprint_source = json.dumps(
        fingerprint_payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    fingerprint = hashlib.sha256(fingerprint_source.encode("utf-8")).hexdigest()[:20]
    return {
        "version": 1,
        "dataset_fingerprint": fingerprint,
        "decision_columns": list(decisions.fieldnames),
        "allowed_decisions": sorted(ALLOWED_DECISIONS),
        "items": items,
        "audio_summary": {
            "mapped": mapped_count,
            "present": present_count,
            "missing": len(items) - present_count,
        },
    }


def json_for_html(value: Any) -> str:
    """Serialize JSON safely inside a script element, including ``</script>``."""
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
  <title>Transcript quality review</title>
  <style>
    :root { color-scheme: light; --ink:#17202a; --muted:#5b6673; --line:#d7dee7; --paper:#fff; --wash:#f3f6f9; --blue:#155eef; --red:#b42318; --green:#067647; --amber:#b54708; }
    * { box-sizing: border-box; }
    body { margin:0; background:var(--wash); color:var(--ink); font:15px/1.45 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
    header { position:sticky; top:0; z-index:10; background:rgba(255,255,255,.97); border-bottom:1px solid var(--line); padding:1rem max(1rem,calc((100vw - 1180px)/2)); }
    h1 { margin:0 0 .25rem; font-size:1.45rem; }
    h2 { margin:.35rem 0; font-size:1.25rem; overflow-wrap:anywhere; }
    p { margin:.35rem 0; }
    main { max-width:1180px; margin:0 auto; padding:1rem; }
    .muted { color:var(--muted); }
    .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(120px,1fr)); gap:.55rem; margin:.8rem 0; }
    .stat { background:var(--wash); border:1px solid var(--line); border-radius:.55rem; padding:.55rem .7rem; }
    .stat strong { display:block; font-size:1.25rem; }
    progress { width:100%; height:.8rem; }
    .filters { display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:.65rem; margin:.8rem 0; }
    label { display:flex; flex-direction:column; gap:.2rem; font-weight:600; }
    input,select,textarea,button { font:inherit; }
    input,select,textarea { width:100%; border:1px solid #aeb8c4; border-radius:.35rem; padding:.45rem; background:white; color:var(--ink); }
    textarea { min-height:3.9rem; resize:vertical; }
    button,.file-button { border:1px solid #9aa7b5; border-radius:.4rem; background:white; color:var(--ink); padding:.48rem .7rem; cursor:pointer; font-weight:650; }
    button:hover,.file-button:hover { background:#edf3ff; }
    button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible { outline:3px solid #84adff; outline-offset:2px; }
    .actions { display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; }
    .file-button input { position:absolute; width:1px; height:1px; opacity:0; }
    #status { min-height:1.5rem; margin:.45rem 0; font-weight:650; }
    .card { background:var(--paper); border:1px solid var(--line); border-left:5px solid #98a2b3; border-radius:.65rem; margin:1rem 0; padding:1rem; box-shadow:0 1px 3px rgba(16,24,40,.06); }
    .card[data-decision="keep"] { border-left-color:var(--green); }
    .card[data-decision="remove"] { border-left-color:var(--red); }
    .card[data-decision="defer"] { border-left-color:var(--amber); }
    .badges { display:flex; flex-wrap:wrap; gap:.35rem; }
    .badge { display:inline-block; background:#eef2f6; border-radius:999px; padding:.17rem .48rem; font-size:.83rem; }
    .badge.missing { color:var(--red); background:#fef3f2; font-weight:700; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:.8rem 1rem; }
    .context { background:var(--wash); border-radius:.4rem; padding:.5rem .65rem; overflow-wrap:anywhere; }
    .issues { overflow-wrap:anywhere; }
    .audio-box { margin:.75rem 0; padding:.7rem; background:#f8fafc; border:1px solid var(--line); border-radius:.45rem; }
    audio { width:100%; }
    .audio-warning { color:var(--red); font-weight:700; }
    fieldset { border:0; padding:0; margin:.8rem 0 0; }
    legend { font-weight:700; margin-bottom:.35rem; }
    .decision-buttons { display:flex; flex-wrap:wrap; gap:.4rem; }
    .decision-buttons button[aria-pressed="true"] { color:white; border-color:transparent; background:var(--blue); }
    .decision-buttons button[data-value="keep"][aria-pressed="true"] { background:var(--green); }
    .decision-buttons button[data-value="remove"][aria-pressed="true"] { background:var(--red); }
    .decision-buttons button[data-value="defer"][aria-pressed="true"] { background:var(--amber); }
    code { font-size:.88em; overflow-wrap:anywhere; }
    .empty { padding:2rem; text-align:center; color:var(--muted); }
    @media (max-width:600px) { header { position:static; } main { padding:.6rem; } .card { padding:.75rem; } }
  </style>
</head>
<body>
<header>
  <h1>Transcript quality review</h1>
  <p class="muted">Recommendations are evidence only. They are never applied automatically. Changes stay in this browser until you export a decisions CSV.</p>
  <div class="stats" aria-label="Review progress">
    <div class="stat"><strong id="total-count">0</strong>Total</div>
    <div class="stat"><strong id="reviewed-count">0</strong>Reviewed</div>
    <div class="stat"><strong id="keep-count">0</strong>Keep</div>
    <div class="stat"><strong id="remove-count">0</strong>Remove</div>
    <div class="stat"><strong id="defer-count">0</strong>Defer</div>
    <div class="stat"><strong id="pending-count">0</strong>Pending / unset</div>
  </div>
  <progress id="progress" value="0" max="1" aria-label="Review completion"></progress>
</header>
<main>
  <section aria-labelledby="filter-heading">
    <h2 id="filter-heading">Filter and decisions</h2>
    <div class="filters">
      <label>Recommendation<select id="recommendation-filter" aria-label="Filter by recommendation"><option value="">All</option></select></label>
      <label>Priority<select id="priority-filter" aria-label="Filter by review priority"><option value="">All</option></select></label>
      <label>Decision<select id="decision-filter" aria-label="Filter by decision"><option value="">All</option><option value="__unset__">Unset</option><option value="pending">Pending</option><option value="keep">Keep</option><option value="remove">Remove</option><option value="defer">Defer</option></select></label>
      <label>Audio batch<select id="batch-filter" aria-label="Filter by audio batch"><option value="">All</option></select></label>
      <label>Room<select id="room-filter" aria-label="Filter by study room"><option value="">All</option></select></label>
      <label>Search text<input id="text-filter" type="search" placeholder="Text, context, issue, participant…" aria-label="Search transcript review rows"></label>
    </div>
    <div class="actions">
      <button id="bulk-recommendations" type="button">Accept keep/remove recommendations for filtered pending rows</button>
      <label class="file-button">Import decisions CSV<input id="import-file" type="file" accept=".csv,text/csv" aria-label="Import decisions CSV"></label>
      <button id="export-decisions" type="button">Export decisions CSV</button>
      <button id="reset-input" type="button">Reset to input decisions</button>
    </div>
    <p id="visible-summary" class="muted"></p>
    <div id="status" role="status" aria-live="polite"></div>
  </section>
  <section id="cards" aria-label="Transcript review cards"></section>
</main>

<template id="card-template">
  <article class="card">
    <div class="badges">
      <span class="badge room"></span><span class="badge batch"></span><span class="badge priority"></span><span class="badge recommendation"></span><span class="badge decision"></span><span class="badge audio-status"></span>
    </div>
    <h2 class="transcript-text"></h2>
    <p class="metadata muted"></p>
    <div class="grid">
      <div><strong>Issues</strong><p class="issues"></p></div>
      <div><strong>Recommendation reason</strong><p class="reason"></p></div>
    </div>
    <div class="grid">
      <div class="context"><strong>Previous</strong><p class="previous"></p></div>
      <div class="context"><strong>Next</strong><p class="next"></p></div>
    </div>
    <div class="audio-box">
      <strong>Review audio</strong><p class="audio-evidence muted"></p>
      <audio controls preload="metadata"></audio><p class="audio-warning" role="alert"></p>
    </div>
    <div class="grid">
      <label>Decision reason<textarea class="decision-reason"></textarea></label>
      <label>Reviewer<input class="reviewer" type="text"></label>
    </div>
    <fieldset><legend>Decision</legend><div class="decision-buttons">
      <button type="button" data-value="keep">Keep</button><button type="button" data-value="remove">Remove</button><button type="button" data-value="defer">Defer</button><button type="button" data-value="pending">Pending</button>
    </div></fieldset>
  </article>
</template>

<script id="dashboard-data" type="application/json">__DASHBOARD_DATA__</script>
<script>
"use strict";
const dashboard = JSON.parse(document.getElementById("dashboard-data").textContent);
const decisionColumns = dashboard.decision_columns.slice();
const allowedDecisions = new Set(dashboard.allowed_decisions);
const items = dashboard.items;
const initialDecisions = new Map(items.map(item => [item.queue.review_id, {...item.decision}]));
const decisions = new Map(items.map(item => [item.queue.review_id, {...item.decision}]));
const storageKey = "transcript-review-dashboard:" + dashboard.dataset_fingerprint;

const byId = id => document.getElementById(id);
const filters = {
  recommendation: byId("recommendation-filter"), priority: byId("priority-filter"), decision: byId("decision-filter"),
  batch: byId("batch-filter"), room: byId("room-filter"), text: byId("text-filter")
};
const statusBox = byId("status");

function setStatus(message, isError=false) {
  statusBox.textContent = message;
  statusBox.style.color = isError ? "var(--red)" : "var(--green)";
}

function normalizedDecision(value) {
  const result = String(value || "").trim().toLowerCase();
  if (!allowedDecisions.has(result)) throw new Error("Unsupported decision: " + value);
  return result;
}

function loadLocalState() {
  try {
    const raw = localStorage.getItem(storageKey);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (!saved || saved.fingerprint !== dashboard.dataset_fingerprint || !Array.isArray(saved.rows)) return;
    const expectedIds = new Set(items.map(item => item.queue.review_id));
    if (saved.rows.length !== expectedIds.size) return;
    for (const row of saved.rows) {
      if (!row || !expectedIds.has(row.review_id)) return;
      normalizedDecision(row.decision);
    }
    for (const row of saved.rows) decisions.set(row.review_id, {...decisions.get(row.review_id), ...row, decision:normalizedDecision(row.decision)});
    setStatus("Restored autosaved decisions from this browser.");
  } catch (error) {
    setStatus("Could not restore browser autosave: " + error.message, true);
  }
}

function orderedDecisionRows() {
  return items.map(item => {
    const stored = decisions.get(item.queue.review_id);
    const row = {};
    for (const column of decisionColumns) row[column] = stored[column] == null ? "" : String(stored[column]);
    return row;
  });
}

function autosave() {
  try {
    localStorage.setItem(storageKey, JSON.stringify({fingerprint:dashboard.dataset_fingerprint, rows:orderedDecisionRows()}));
  } catch (error) {
    setStatus("Could not autosave in this browser: " + error.message, true);
  }
}

function addOptions(select, values) {
  for (const value of [...new Set(values)].sort((a,b) => a.localeCompare(b))) {
    const option = document.createElement("option"); option.value = value; option.textContent = value; select.appendChild(option);
  }
}
addOptions(filters.recommendation, items.map(item => item.queue.recommended_action || "(blank)"));
addOptions(filters.priority, items.map(item => item.queue.review_priority || "(blank)"));
addOptions(filters.batch, items.map(item => item.audio.batch));
addOptions(filters.room, items.map(item => item.queue.study_room_id));

function itemMatches(item) {
  const q = item.queue, d = decisions.get(q.review_id), decision = normalizedDecision(d.decision);
  if (filters.recommendation.value && (q.recommended_action || "(blank)") !== filters.recommendation.value) return false;
  if (filters.priority.value && (q.review_priority || "(blank)") !== filters.priority.value) return false;
  if (filters.decision.value === "__unset__" && decision !== "") return false;
  if (filters.decision.value && filters.decision.value !== "__unset__" && decision !== filters.decision.value) return false;
  if (filters.batch.value && item.audio.batch !== filters.batch.value) return false;
  if (filters.room.value && q.study_room_id !== filters.room.value) return false;
  const needle = filters.text.value.trim().toLocaleLowerCase();
  if (needle) {
    const haystack = [q.text,q.previous_text,q.next_text,q.recommendation_reason,q.blocking_issue_types,q.advisory_issue_types,q.study_room_id,q.participant_id,q.publisher_identity,item.audio.evidence].join(" ").toLocaleLowerCase();
    if (!haystack.includes(needle)) return false;
  }
  return true;
}

function updateCounts() {
  const counts = {keep:0,remove:0,defer:0,pending:0,unset:0};
  for (const item of items) {
    const value = normalizedDecision(decisions.get(item.queue.review_id).decision);
    if (value === "") counts.unset++; else counts[value]++;
  }
  const reviewed = counts.keep + counts.remove + counts.defer;
  byId("total-count").textContent = items.length;
  byId("reviewed-count").textContent = reviewed;
  byId("keep-count").textContent = counts.keep;
  byId("remove-count").textContent = counts.remove;
  byId("defer-count").textContent = counts.defer;
  byId("pending-count").textContent = counts.pending + counts.unset;
  const progress = byId("progress"); progress.max = items.length || 1; progress.value = reviewed;
}

function setDecision(reviewId, value) {
  const row = decisions.get(reviewId); row.decision = normalizedDecision(value); row.decided_at_utc = new Date().toISOString();
  autosave(); render();
}

function textOrDash(value) { return value === undefined || value === null || value === "" ? "—" : String(value); }

function renderCard(item) {
  const q = item.queue, d = decisions.get(q.review_id);
  const node = byId("card-template").content.firstElementChild.cloneNode(true);
  const decision = normalizedDecision(d.decision);
  node.dataset.decision = decision;
  node.dataset.reviewId = q.review_id;
  node.querySelector(".room").textContent = "Room " + textOrDash(q.study_room_id);
  node.querySelector(".batch").textContent = "Audio batch " + item.audio.batch;
  node.querySelector(".priority").textContent = "Priority: " + textOrDash(q.review_priority);
  node.querySelector(".recommendation").textContent = "Recommendation: " + textOrDash(q.recommended_action);
  node.querySelector(".decision").textContent = "Decision: " + (decision || "unset");
  const audioStatus = node.querySelector(".audio-status");
  audioStatus.textContent = item.audio.missing ? "Audio missing" : (item.audio.grouped ? "Grouped audio" : "Audio ready");
  if (item.audio.missing) audioStatus.classList.add("missing");
  node.querySelector(".transcript-text").textContent = textOrDash(q.text);
  node.querySelector(".metadata").textContent = `Review ${q.review_id} · rank ${textOrDash(q.review_rank)} · segment ${textOrDash(q.segment_index)} · avg_logprob ${textOrDash(q.avg_logprob)} · grid ${textOrDash(q.task_grid)} · speaker ${textOrDash(q.publisher_identity)}`;
  const issues = [q.blocking_issue_types && "Blocking: " + q.blocking_issue_types, q.advisory_issue_types && "Advisory: " + q.advisory_issue_types].filter(Boolean).join("; ");
  node.querySelector(".issues").textContent = issues || "No issue labels supplied.";
  node.querySelector(".reason").textContent = textOrDash(q.recommendation_reason);
  node.querySelector(".previous").textContent = `${textOrDash(q.previous_segment_index)}: ${textOrDash(q.previous_text)}`;
  node.querySelector(".next").textContent = `${textOrDash(q.next_segment_index)}: ${textOrDash(q.next_text)}`;
  node.querySelector(".audio-evidence").textContent = item.audio.evidence || "Use the audio with the transcript and neighboring context.";
  const audio = node.querySelector("audio"), warning = node.querySelector(".audio-warning");
  audio.setAttribute("aria-label", "Review audio for " + q.review_id);
  if (item.audio.missing) { audio.hidden = true; warning.textContent = item.audio.missing_reason; }
  else { audio.src = item.audio.url; warning.hidden = true; }
  const reasonInput = node.querySelector(".decision-reason");
  reasonInput.value = d.decision_reason || ""; reasonInput.setAttribute("aria-label", "Decision reason for " + q.review_id);
  reasonInput.addEventListener("input", () => { d.decision_reason = reasonInput.value; autosave(); });
  const reviewerInput = node.querySelector(".reviewer");
  reviewerInput.value = d.decided_by || ""; reviewerInput.setAttribute("aria-label", "Reviewer for " + q.review_id);
  reviewerInput.addEventListener("input", () => { d.decided_by = reviewerInput.value; autosave(); });
  for (const button of node.querySelectorAll(".decision-buttons button")) {
    const selected = button.dataset.value === decision;
    button.setAttribute("aria-pressed", selected ? "true" : "false");
    button.setAttribute("aria-label", `${button.textContent} ${q.review_id}`);
    button.addEventListener("click", () => setDecision(q.review_id, button.dataset.value));
  }
  return node;
}

function render() {
  updateCounts();
  const visible = items.filter(itemMatches), container = byId("cards");
  container.replaceChildren();
  byId("visible-summary").textContent = `Showing ${visible.length} of ${items.length} review rows. ${dashboard.audio_summary.missing} row(s) have missing audio.`;
  if (!visible.length) { const message=document.createElement("p"); message.className="empty"; message.textContent="No review rows match these filters."; container.appendChild(message); return; }
  const fragment=document.createDocumentFragment(); for (const item of visible) fragment.appendChild(renderCard(item)); container.appendChild(fragment);
}

for (const control of Object.values(filters)) control.addEventListener("input", render);

byId("bulk-recommendations").addEventListener("click", () => {
  const candidates = items.filter(itemMatches).filter(item => {
    const decision = normalizedDecision(decisions.get(item.queue.review_id).decision);
    return (decision === "" || decision === "pending") && (item.queue.recommended_action === "keep" || item.queue.recommended_action === "remove");
  });
  if (!candidates.length) { setStatus("No filtered pending rows have keep/remove recommendations."); return; }
  if (!window.confirm(`Apply keep/remove recommendations to ${candidates.length} filtered pending row(s)? Listen recommendations will not be changed.`)) return;
  const now = new Date().toISOString();
  for (const item of candidates) { const row=decisions.get(item.queue.review_id); row.decision=item.queue.recommended_action; row.decided_at_utc=now; }
  autosave(); setStatus(`Applied ${candidates.length} recommendations. Export the decisions CSV to save them outside this browser.`); render();
});

function csvCell(value) {
  const text = value == null ? "" : String(value);
  return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"','""') + '"' : text;
}
function decisionsCsv() {
  const lines = [decisionColumns.map(csvCell).join(",")];
  for (const row of orderedDecisionRows()) lines.push(decisionColumns.map(column => csvCell(row[column])).join(","));
  return lines.join("\r\n") + "\r\n";
}
byId("export-decisions").addEventListener("click", () => {
  const blob = new Blob([decisionsCsv()], {type:"text/csv;charset=utf-8"});
  const url=URL.createObjectURL(blob), link=document.createElement("a"); link.href=url; link.download="transcription_review_decisions.csv"; document.body.appendChild(link); link.click(); link.remove(); URL.revokeObjectURL(url);
  setStatus("Exported decisions CSV in the original column order.");
});

function parseCsv(text) {
  if (text.charCodeAt(0) === 0xFEFF) text=text.slice(1);
  const rows=[]; let row=[], field="", quoted=false;
  for (let i=0; i<text.length; i++) {
    const char=text[i];
    if (quoted) {
      if (char === '"' && text[i+1] === '"') { field+='"'; i++; }
      else if (char === '"') quoted=false;
      else field+=char;
    } else if (char === '"' && field === "") quoted=true;
    else if (char === ",") { row.push(field); field=""; }
    else if (char === "\n" || char === "\r") {
      if (char === "\r" && text[i+1] === "\n") i++;
      row.push(field); rows.push(row); row=[]; field="";
    } else field+=char;
  }
  if (quoted) throw new Error("CSV ends inside a quoted field.");
  if (field !== "" || row.length) { row.push(field); rows.push(row); }
  return rows;
}

function importDecisionText(text) {
  const parsed=parseCsv(text); if (!parsed.length) throw new Error("CSV is empty.");
  if (JSON.stringify(parsed[0]) !== JSON.stringify(decisionColumns)) throw new Error("CSV columns/order do not match the original decisions CSV.");
  if (parsed.length-1 !== items.length) throw new Error(`Expected ${items.length} decision rows; found ${parsed.length-1}.`);
  const imported=new Map();
  for (let index=1; index<parsed.length; index++) {
    const values=parsed[index]; if (values.length !== decisionColumns.length) throw new Error(`CSV row ${index+1} has the wrong number of values.`);
    const row=Object.fromEntries(decisionColumns.map((column,columnIndex) => [column,values[columnIndex]]));
    if (imported.has(row.review_id)) throw new Error("Duplicate review_id in import: " + row.review_id);
    row.decision=normalizedDecision(row.decision); imported.set(row.review_id,row);
  }
  for (const item of items) {
    const q=item.queue,row=imported.get(q.review_id); if (!row) throw new Error("Missing review_id in import: " + q.review_id);
    if (row.transcript_relative_path !== q.transcript_relative_path || row.segment_index !== q.segment_index) throw new Error("Transcript/segment key mismatch for " + q.review_id);
  }
  for (const reviewId of imported.keys()) if (!decisions.has(reviewId)) throw new Error("Unknown review_id in import: " + reviewId);
  for (const [reviewId,row] of imported) decisions.set(reviewId,row);
  autosave(); render(); setStatus("Imported and validated decisions CSV.");
}

byId("import-file").addEventListener("change", async event => {
  const file=event.target.files[0]; if (!file) return;
  try { importDecisionText(await file.text()); } catch (error) { setStatus("Import failed: " + error.message, true); }
  event.target.value="";
});

byId("reset-input").addEventListener("click", () => {
  if (!window.confirm("Discard this browser's edits and restore the input decisions CSV?")) return;
  for (const [reviewId,row] of initialDecisions) decisions.set(reviewId,{...row});
  localStorage.removeItem(storageKey); setStatus("Restored the decisions supplied when this dashboard was built."); render();
});

loadLocalState();
render();
</script>
</body>
</html>
'''


def render_html(data: dict[str, Any]) -> str:
    return HTML_TEMPLATE.replace("__DASHBOARD_DATA__", json_for_html(data))


def atomic_write_text(path: Path, content: str, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise DashboardError(
            f"Output already exists; use --overwrite to replace it: {path}"
        )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DashboardError(f"Could not create output directory {path.parent}: {exc}") from exc

    temporary_path: Path | None = None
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
            temporary_path = Path(output_file.name)
            output_file.write(content)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
    except OSError as exc:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise DashboardError(f"Could not write dashboard {path}: {exc}") from exc


def build_dashboard(
    queue_csv: Path,
    decisions_csv: Path,
    audio_root: Path,
    output_html: Path,
    *,
    overwrite: bool = False,
) -> DashboardSummary:
    if output_html.exists() and not overwrite:
        raise DashboardError(
            f"Output already exists; use --overwrite to replace it: {output_html}"
        )
    queue = read_csv_document(queue_csv, "Review queue")
    decisions = read_csv_document(decisions_csv, "Decisions")
    _, decisions_by_id = validate_inputs(queue, decisions)
    audio_mappings = load_audio_mappings(audio_root.resolve())
    data = build_dashboard_data(
        queue, decisions, decisions_by_id, audio_mappings, output_html.resolve()
    )
    content = render_html(data)
    atomic_write_text(output_html, content, overwrite)
    return DashboardSummary(
        queue_count=len(queue.rows),
        mapped_audio_count=data["audio_summary"]["mapped"],
        missing_audio_count=data["audio_summary"]["missing"],
        output_path=output_html,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = build_dashboard(
            args.queue_csv,
            args.decisions_csv,
            args.audio_root,
            args.output_html,
            overwrite=args.overwrite,
        )
    except DashboardError as exc:
        eprint(f"error: {exc}")
        return 1
    print(
        f"Wrote {summary.output_path} with {summary.queue_count} review rows, "
        f"{summary.mapped_audio_count} audio mappings, and "
        f"{summary.missing_audio_count} missing audio row(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
