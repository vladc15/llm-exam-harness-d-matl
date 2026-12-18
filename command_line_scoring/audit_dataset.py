#!/usr/bin/env python3
"""Inventory source documents for the heterogeneous exam benchmark.

The audit is read-only: it never modifies files below ``--data-root``.
It writes one JSON object per source file to a JSONL output, including hashes,
PDF metadata, conservative filename/text heuristics, and explicit errors.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

from pypdf import PdfReader


DEFAULT_MAX_BYTES = 100 * 1024 * 1024
PDF_TEXT_MAX_BYTES = 25 * 1024 * 1024
TEXT_PREVIEW_CHARS = 1000
TEXT_PREVIEW_PAGES = 3
SOLUTION_MARKERS = (
    "solution",
    "solutions",
    "lösung",
    "lösungen",
    "musterlösung",
    "answer key",
    "answer",
    "antwort",
)
QUESTION_MARKERS = (
    "exam",
    "prüfung",
    "pruefung",
    "klausur",
    "probeklausur",
    "midterm",
    "test",
    "aufgabe",
    "problem",
    "question",
)
EXERCISE_MARKERS = (
    "exercise",
    "exercises",
    "übung",
    "übungen",
    "training",
    "trainingsaufgaben",
)


@dataclass
class AuditRecord:
    path: str
    course: str
    directory_role: str
    extension: str
    size_bytes: int
    sha256: str
    excluded: bool
    exclusion_reason: str | None
    page_count: int | None
    has_extractable_text: bool | None
    text_preview: str
    likely_contains_questions: bool
    likely_contains_solutions: bool
    likely_contains_exercises: bool
    extraction_error: str | None
    review_status: str


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_name(path: Path) -> str:
    return re.sub(r"[\W_]+", " ", path.stem.casefold(), flags=re.UNICODE).strip()


def _contains_marker(text: str, markers: tuple[str, ...]) -> bool:
    normalized = re.sub(r"\s+", " ", text.casefold())
    return any(marker in normalized for marker in markers)


def _course_for(path: Path, root: Path) -> str:
    relative = path.relative_to(root)
    return relative.parts[0] if len(relative.parts) > 1 else ""


def _directory_role(path: Path, root: Path) -> str:
    relative_parts = {part.casefold() for part in path.relative_to(root).parts[:-1]}
    if "exams" in relative_parts:
        return "exam"
    if "materials" in relative_parts:
        return "material"
    return "other"


def _pdf_facts(path: Path) -> tuple[int, bool, str]:
    reader = PdfReader(str(path), strict=False)
    page_text = []
    for page in reader.pages[:TEXT_PREVIEW_PAGES]:
        page_text.append(page.extract_text() or "")
    text = "\n".join(page_text)
    preview = re.sub(r"\s+", " ", text).strip()[:TEXT_PREVIEW_CHARS]
    return len(reader.pages), bool(text.strip()), preview


def audit_file(path: Path, root: Path, max_bytes: int) -> AuditRecord:
    size = path.stat().st_size
    relative = path.relative_to(root).as_posix()
    extension = path.suffix.casefold()
    course = _course_for(path, root)
    role = _directory_role(path, root)
    name_text = _normalized_name(path)
    extraction_error = None
    page_count: int | None = None
    has_text: bool | None = None
    preview = ""

    if size > max_bytes:
        excluded = True
        exclusion_reason = f"file_size_exceeds_{max_bytes}_bytes"
    else:
        excluded = False
        exclusion_reason = None

    if extension == ".pdf" and not excluded and size <= PDF_TEXT_MAX_BYTES:
        try:
            page_count, has_text, preview = _pdf_facts(path)
        except Exception as exc:
            extraction_error = f"{type(exc).__name__}: {exc}"
    elif extension == ".pdf":
        extraction_error = (
            "skipped_because_file_is_excluded"
            if excluded
            else f"skipped_pdf_text_above_{PDF_TEXT_MAX_BYTES}_bytes"
        )

    heuristic_text = f"{name_text} {preview}"
    likely_solutions = _contains_marker(heuristic_text, SOLUTION_MARKERS)
    likely_exercises = _contains_marker(heuristic_text, EXERCISE_MARKERS)
    likely_questions = (
        role == "exam"
        or _contains_marker(heuristic_text, QUESTION_MARKERS)
    )
    if likely_exercises:
        likely_questions = True

    return AuditRecord(
        path=relative,
        course=course,
        directory_role=role,
        extension=extension,
        size_bytes=size,
        sha256=_hash_file(path),
        excluded=excluded,
        exclusion_reason=exclusion_reason,
        page_count=page_count,
        has_extractable_text=has_text,
        text_preview=preview,
        likely_contains_questions=likely_questions,
        likely_contains_solutions=likely_solutions,
        likely_contains_exercises=likely_exercises,
        extraction_error=extraction_error,
        review_status="unreviewed",
    )


def audit_dataset(root: Path, max_bytes: int) -> list[dict[str, Any]]:
    if not root.is_dir():
        raise ValueError(f"Data root is not a directory: {root}")
    records = []
    for path in sorted((item for item in root.rglob("*") if item.is_file()),
                       key=lambda item: item.relative_to(root).as_posix().casefold()):
        records.append(asdict(audit_file(path, root, max_bytes)))
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(
        json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n"
        for record in records
    ).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as temporary:
        temporary.write(content)
        temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../../data"))
    parser.add_argument(
        "--output", type=Path, default=Path("../../benchmark/inventory/source_files.jsonl")
    )
    parser.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_BYTES)
    args = parser.parse_args(argv)
    if args.max_file_bytes <= 0:
        parser.error("--max-file-bytes must be positive")
    try:
        records = audit_dataset(args.data_root.resolve(), args.max_file_bytes)
        _write_jsonl(args.output.resolve(), records)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {len(records)} records to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
