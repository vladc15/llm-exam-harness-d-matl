# llm-exam-harness-matl

## Dataset inventory

The first step for the heterogeneous benchmark is a read-only source audit.
From `command_line_scoring`, run:

```text
python audit_dataset.py --data-root ..\..\data ^
  --output ..\..\benchmark\inventory\source_files.jsonl
```

The audit records one JSON object per source file, including its SHA-256 hash,
course, directory role, size, PDF page/text facts, conservative filename/text
heuristics, and explicit size or extraction errors. Files above the 100 MB
inclusion threshold are recorded but not deleted. PDF text extraction is
bounded to files at or below 25 MB; larger files remain inventoried and are
marked for later review.