#!/usr/bin/env python3
"""Resolve deferred transcript-review decisions without altering the submission.

The submitted decision ledger is archived byte-for-byte.  A separate resolution
ledger supplies a final ``keep`` or ``remove`` decision for every submitted
``defer`` row.  Directly submitted keep/remove decisions are preserved exactly.

Usage::

    python scripts/resolve_transcript_review_deferrals.py \
      REVIEW_QUEUE_CSV SUBMITTED_DECISIONS_CSV DEFERRAL_RESOLUTIONS_CSV \
      RESOLVED_DECISIONS_CSV SUBMISSION_ARCHIVE_CSV [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


QUEUE_REQUIRED = {
    "review_id",
    "transcript_relative_path",
    "segment_index",
    "text",
}
DECISION_REQUIRED = {
    "review_id",
    "decision",
    "decision_reason",
    "decided_by",
    "decided_at_utc",
}
RESOLUTION_FIELDS = (
    "review_id",
    "decision",
    "decision_reason",
    "resolved_by",
    "resolved_at_utc",
)
IDENTITY_FIELDS = ("transcript_relative_path", "segment_index")
UTC_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]+)?Z\Z"
)


class DeferralResolutionError(ValueError):
    """The ledgers cannot be merged safely."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    raw_bytes: bytes


@dataclass(frozen=True)
class ResolutionSummary:
    submitted_count: int
    direct_keep_count: int
    direct_remove_count: int
    resolved_keep_count: int
    resolved_remove_count: int
    resolved_output: Path
    archive_output: Path


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Archive a submitted transcript-review ledger and resolve every "
            "deferred row from a separate audited resolution ledger."
        )
    )
    parser.add_argument("review_queue_csv", type=Path)
    parser.add_argument("submitted_decisions_csv", type=Path)
    parser.add_argument("deferral_resolutions_csv", type=Path)
    parser.add_argument("resolved_decisions_csv", type=Path)
    parser.add_argument("submission_archive_csv", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace the resolved ledger; archives are immutable",
    )
    return parser.parse_args(argv)


def read_csv_document(path: Path, label: str) -> CsvDocument:
    if not path.is_file():
        raise DeferralResolutionError(f"{label} CSV does not exist: {path}")
    try:
        raw_bytes = path.read_bytes()
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                fieldnames = tuple(next(reader))
            except StopIteration as error:
                raise DeferralResolutionError(
                    f"{label} CSV is empty: {path}"
                ) from error
            if not fieldnames or any(not field for field in fieldnames):
                raise DeferralResolutionError(
                    f"{label} CSV has an empty column name: {path}"
                )
            duplicates = sorted(
                {field for field in fieldnames if fieldnames.count(field) > 1}
            )
            if duplicates:
                raise DeferralResolutionError(
                    f"{label} CSV has duplicate columns: " + ", ".join(duplicates)
                )
            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(fieldnames):
                    raise DeferralResolutionError(
                        f"{label} CSV line {line_number} has {len(values)} values; "
                        f"expected {len(fieldnames)}."
                    )
                rows.append(dict(zip(fieldnames, values)))
    except UnicodeError as error:
        raise DeferralResolutionError(
            f"{label} CSV is not valid UTF-8: {path}: {error}"
        ) from error
    except csv.Error as error:
        raise DeferralResolutionError(
            f"Could not parse {label} CSV {path}: {error}"
        ) from error
    except OSError as error:
        raise DeferralResolutionError(
            f"Could not read {label} CSV {path}: {error}"
        ) from error
    return CsvDocument(path, fieldnames, tuple(rows), raw_bytes)


def require_fields(document: CsvDocument, fields: set[str], label: str) -> None:
    missing = sorted(fields - set(document.fieldnames))
    if missing:
        raise DeferralResolutionError(
            f"{label} CSV is missing required columns: " + ", ".join(missing)
        )


def index_unique(
    document: CsvDocument, label: str
) -> dict[str, tuple[int, dict[str, str]]]:
    indexed: dict[str, tuple[int, dict[str, str]]] = {}
    for line_number, row in enumerate(document.rows, start=2):
        review_id = row.get("review_id", "")
        if not review_id:
            raise DeferralResolutionError(
                f"{label} CSV line {line_number} has a blank review_id."
            )
        if review_id in indexed:
            raise DeferralResolutionError(
                f"{label} CSV has duplicate review_id {review_id!r} at lines "
                f"{indexed[review_id][0]} and {line_number}."
            )
        indexed[review_id] = (line_number, row)
    return indexed


def validate_paths(
    inputs: Sequence[Path], resolved: Path, archive: Path, overwrite: bool
) -> None:
    resolved_inputs = {path.resolve(strict=False) for path in inputs}
    output_paths = (resolved, archive)
    if resolved.resolve(strict=False) == archive.resolve(strict=False):
        raise DeferralResolutionError("Resolved ledger and archive must differ.")
    collisions = [
        path for path in output_paths if path.resolve(strict=False) in resolved_inputs
    ]
    if collisions:
        raise DeferralResolutionError(
            "Outputs must not replace input CSVs: "
            + ", ".join(str(path) for path in collisions)
        )
    if archive.exists():
        raise FileExistsError(f"Immutable submission archive already exists: {archive}")
    if resolved.exists() and not overwrite:
        raise FileExistsError(
            f"Resolved decision ledger already exists: {resolved}. "
            "Re-run with --overwrite to replace it."
        )
    for path in output_paths:
        if path.parent.exists() and not path.parent.is_dir():
            raise DeferralResolutionError(
                f"Output parent is not a directory: {path.parent}"
            )
        if path.exists() and not path.is_file():
            raise DeferralResolutionError(
                f"Output target must be a regular file: {path}"
            )


def merge_decisions(
    queue: CsvDocument,
    submitted: CsvDocument,
    resolutions: CsvDocument,
) -> tuple[list[dict[str, str]], tuple[int, int, int, int]]:
    require_fields(queue, QUEUE_REQUIRED, "Review queue")
    require_fields(submitted, DECISION_REQUIRED, "Submitted decisions")
    if resolutions.fieldnames != RESOLUTION_FIELDS:
        raise DeferralResolutionError(
            "Deferral resolutions CSV must have exactly these columns in order: "
            + ", ".join(RESOLUTION_FIELDS)
        )

    queue_by_id = index_unique(queue, "Review queue")
    submitted_by_id = index_unique(submitted, "Submitted decisions")
    resolutions_by_id = index_unique(resolutions, "Deferral resolutions")
    if set(submitted_by_id) != set(queue_by_id):
        missing = sorted(set(queue_by_id) - set(submitted_by_id))
        extra = sorted(set(submitted_by_id) - set(queue_by_id))
        raise DeferralResolutionError(
            "Submitted decision IDs do not exactly match the review queue "
            f"(missing={missing[:5]}, extra={extra[:5]})."
        )

    deferred_ids: set[str] = set()
    direct_keep = direct_remove = 0
    for review_id, (line_number, submitted_row) in submitted_by_id.items():
        queue_line, queue_row = queue_by_id[review_id]
        for field in IDENTITY_FIELDS:
            if field not in submitted.fieldnames:
                continue
            submitted_value = submitted_row[field]
            if submitted_value and submitted_value != queue_row[field]:
                raise DeferralResolutionError(
                    f"Submitted decisions line {line_number} does not match "
                    f"review queue line {queue_line}: {field}={submitted_value!r}, "
                    f"expected {queue_row[field]!r}."
                )
        decision = submitted_row["decision"].strip().casefold()
        if decision == "defer":
            deferred_ids.add(review_id)
        elif decision == "keep":
            direct_keep += 1
        elif decision == "remove":
            direct_remove += 1
        else:
            raise DeferralResolutionError(
                f"Submitted decisions line {line_number} has invalid decision "
                f"{submitted_row['decision']!r}; expected keep, remove, or defer."
            )

    if set(resolutions_by_id) != deferred_ids:
        missing = sorted(deferred_ids - set(resolutions_by_id))
        extra = sorted(set(resolutions_by_id) - deferred_ids)
        raise DeferralResolutionError(
            "Deferral resolution IDs must exactly match submitted defers "
            f"(missing={missing[:5]}, extra={extra[:5]})."
        )

    resolved_keep = resolved_remove = 0
    merged: list[dict[str, str]] = []
    for submitted_row in submitted.rows:
        review_id = submitted_row["review_id"]
        resolution_entry = resolutions_by_id.get(review_id)
        if resolution_entry is None:
            merged.append(dict(submitted_row))
            continue
        resolution_line, resolution = resolution_entry
        decision = resolution["decision"].strip().casefold()
        if decision not in {"keep", "remove"}:
            raise DeferralResolutionError(
                f"Deferral resolutions line {resolution_line} has invalid "
                f"decision {resolution['decision']!r}; expected keep or remove."
            )
        if not resolution["decision_reason"].strip():
            raise DeferralResolutionError(
                f"Deferral resolutions line {resolution_line} has a blank "
                "decision_reason."
            )
        if not resolution["resolved_by"].strip():
            raise DeferralResolutionError(
                f"Deferral resolutions line {resolution_line} has a blank resolved_by."
            )
        if not UTC_TIMESTAMP.fullmatch(resolution["resolved_at_utc"].strip()):
            raise DeferralResolutionError(
                f"Deferral resolutions line {resolution_line} has invalid UTC "
                f"timestamp {resolution['resolved_at_utc']!r}."
            )
        row = dict(submitted_row)
        row["decision"] = decision
        row["decision_reason"] = resolution["decision_reason"]
        row["decided_by"] = resolution["resolved_by"]
        row["decided_at_utc"] = resolution["resolved_at_utc"]
        merged.append(row)
        if decision == "keep":
            resolved_keep += 1
        else:
            resolved_remove += 1
    return merged, (direct_keep, direct_remove, resolved_keep, resolved_remove)


def stage_csv(
    target: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, str]]
) -> Path:
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(fieldnames),
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
        output_file.flush()
        os.fsync(output_file.fileno())
        return Path(output_file.name)


def stage_bytes(target: Path, content: bytes) -> Path:
    with tempfile.NamedTemporaryFile(
        "wb",
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    ) as output_file:
        output_file.write(content)
        output_file.flush()
        os.fsync(output_file.fileno())
        return Path(output_file.name)


def commit_outputs(
    resolved: Path,
    archive: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, str]],
    submitted_bytes: bytes,
) -> None:
    for path in (resolved, archive):
        path.parent.mkdir(parents=True, exist_ok=True)
    staged_resolved = stage_csv(resolved, fieldnames, rows)
    staged_archive = stage_bytes(archive, submitted_bytes)
    backup: Path | None = None
    replaced_resolved = False
    committed_archive = False
    try:
        if resolved.exists():
            with tempfile.NamedTemporaryFile(
                dir=resolved.parent,
                prefix=f".{resolved.name}.",
                suffix=".backup",
                delete=False,
            ) as backup_file:
                backup = Path(backup_file.name)
            shutil.copy2(resolved, backup)
        os.replace(staged_resolved, resolved)
        replaced_resolved = True
        os.replace(staged_archive, archive)
        committed_archive = True
    except Exception as error:
        if committed_archive:
            archive.unlink(missing_ok=True)
        if replaced_resolved:
            if backup is None:
                resolved.unlink(missing_ok=True)
            else:
                os.replace(backup, resolved)
        raise DeferralResolutionError(
            f"Could not atomically commit resolved decisions and archive: {error}"
        ) from error
    finally:
        staged_resolved.unlink(missing_ok=True)
        staged_archive.unlink(missing_ok=True)
        if backup is not None:
            backup.unlink(missing_ok=True)


def resolve_deferrals(
    review_queue_csv: Path,
    submitted_decisions_csv: Path,
    deferral_resolutions_csv: Path,
    resolved_decisions_csv: Path,
    submission_archive_csv: Path,
    overwrite: bool = False,
) -> ResolutionSummary:
    inputs = (review_queue_csv, submitted_decisions_csv, deferral_resolutions_csv)
    validate_paths(
        inputs,
        resolved_decisions_csv,
        submission_archive_csv,
        overwrite,
    )
    queue = read_csv_document(review_queue_csv, "Review queue")
    submitted = read_csv_document(submitted_decisions_csv, "Submitted decisions")
    resolutions = read_csv_document(deferral_resolutions_csv, "Deferral resolutions")
    rows, counts = merge_decisions(queue, submitted, resolutions)
    commit_outputs(
        resolved_decisions_csv,
        submission_archive_csv,
        submitted.fieldnames,
        rows,
        submitted.raw_bytes,
    )
    direct_keep, direct_remove, resolved_keep, resolved_remove = counts
    return ResolutionSummary(
        submitted_count=len(submitted.rows),
        direct_keep_count=direct_keep,
        direct_remove_count=direct_remove,
        resolved_keep_count=resolved_keep,
        resolved_remove_count=resolved_remove,
        resolved_output=resolved_decisions_csv,
        archive_output=submission_archive_csv,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = resolve_deferrals(
        args.review_queue_csv,
        args.submitted_decisions_csv,
        args.deferral_resolutions_csv,
        args.resolved_decisions_csv,
        args.submission_archive_csv,
        overwrite=args.overwrite,
    )
    print(
        "Deferral resolution summary: "
        f"submitted={summary.submitted_count}, "
        f"direct_keep={summary.direct_keep_count}, "
        f"direct_remove={summary.direct_remove_count}, "
        f"resolved_keep={summary.resolved_keep_count}, "
        f"resolved_remove={summary.resolved_remove_count}"
    )
    print(f"Wrote: {summary.resolved_output}")
    print(f"Archived: {summary.archive_output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DeferralResolutionError, FileExistsError, OSError) as fatal_error:
        eprint(f"ERROR: {fatal_error}")
        raise SystemExit(2) from fatal_error
