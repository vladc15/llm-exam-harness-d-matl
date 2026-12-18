from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pypdf import PdfWriter

import audit_dataset as tool


def make_pdf(path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with path.open("wb") as output:
        writer.write(output)


class AuditTests(unittest.TestCase):
    def test_audit_records_pdf_facts_and_heuristics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            source = root / "Mechanik" / "exams"
            source.mkdir(parents=True)
            pdf = source / "FS2023 Exam.pdf"
            make_pdf(pdf)

            with patch.object(
                tool, "_pdf_facts", return_value=(1, True, "Aufgabe 1 Solution: final answer")
            ):
                records = tool.audit_dataset(root, max_bytes=100_000)

            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["path"], "Mechanik/exams/FS2023 Exam.pdf")
            self.assertEqual(record["course"], "Mechanik")
            self.assertEqual(record["directory_role"], "exam")
            self.assertEqual(record["page_count"], 1)
            self.assertTrue(record["likely_contains_questions"])
            self.assertTrue(record["likely_contains_solutions"])
            self.assertEqual(record["review_status"], "unreviewed")
            self.assertEqual(len(record["sha256"]), 64)

    def test_large_files_are_excluded_but_hashed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            source = root / "Course" / "materials"
            source.mkdir(parents=True)
            file_path = source / "notes.txt"
            file_path.write_bytes(b"12345")

            record = tool.audit_dataset(root, max_bytes=4)[0]

            self.assertTrue(record["excluded"])
            self.assertEqual(
                record["exclusion_reason"], "file_size_exceeds_4_bytes"
            )
            self.assertEqual(record["sha256"], tool._hash_file(file_path))
            self.assertIsNone(record["page_count"])

    def test_jsonl_writer_is_parseable(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "nested" / "source_files.jsonl"
            tool._write_jsonl(output, [{"path": "a", "size_bytes": 1}])
            with output.open(encoding="utf-8") as source:
                self.assertEqual(json.loads(source.readline())["path"], "a")
