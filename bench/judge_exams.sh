#!/usr/bin/env bash
# Judge specific exams with retries, into a given output dir, at a given image DPI.
# Usage (WSL, dslab env active): bench/judge_exams.sh <workspace_dir> <out_dir> <dpi> <tries> Exam004 Exam007 ...
set -u
WS="$(cd "$1" && pwd)"; OUT="$2"; DPI="$3"; TRIES="$4"; shift 4
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
cd "$(dirname "$0")/../command_line_scoring"
for exam in "$@"; do
  for try in $(seq 1 "$TRIES"); do
    SCORING_IMAGE_DPI="$DPI" python score_exams.py --config "$WS/exam_config.json" --exam "$exam.pdf" \
      --output-dir "$OUT" > "$OUT/$exam.try$try.log" 2>&1
    if [ -f "$OUT/$exam.json" ]; then echo "$exam: ok after $try tries (dpi $DPI)"; break; fi
    echo "$exam: try $try failed: $(grep -m1 FAILED "$OUT/$exam.try$try.log" | cut -c1-110)"
  done
done
