#!/usr/bin/env bash
# Re-run the (resumable) judge batch until N exams have a result or MAX passes are used.
# Usage (WSL, dslab env active, from anywhere): bench/judge_loop.sh <workspace_dir> <target_done> [max_passes]
set -u
WS="$(cd "$1" && pwd)"
TARGET="$2"
MAX="${3:-8}"
cd "$(dirname "$0")/../command_line_scoring"
for pass in $(seq 1 "$MAX"); do
  python score_exams.py --config "$WS/exam_config.json" > "$WS/judge_loop_$pass.log" 2>&1
  done_n=$(ls "$WS"/evals/Exam*.json 2>/dev/null | wc -l)
  echo "pass $pass: $done_n exams done"
  [ "$done_n" -ge "$TARGET" ] && break
done
